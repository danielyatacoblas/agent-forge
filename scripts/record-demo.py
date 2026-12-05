"""Record the Agent Forge demo video from real command runs. No paid API is called.

    python scripts/record-demo.py capture   # runs the commands, saves docs/media/demo-session.json
    python scripts/record-demo.py render    # docs/media/demo.mp4 and demo.gif
    python scripts/record-demo.py screens   # docs/screens/*.png and docs/showcase.png (2x)

`capture` warms up the local models, then runs every command for real in a temporary
folder: `forge new`, an edit of agent.yaml, `forge validate`, `forge run` on a local Ollama
model (default qwen3:4b), the run trace, `forge eval` with the same model as the agent and
a judge from another family (default llama3.2:3b), and `forge cost`. Local inference on a
CPU is slow, so long waits are shown compressed, with the real duration on screen.

`render` and `screens` need Pillow (dev dependency); `render` also needs ffmpeg on PATH.
Run inside the project environment: `uv run python scripts/record-demo.py ...`.
OLLAMA_HOST and OLLAMA_TIMEOUT are passed through.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"
SESSION = MEDIA / "demo-session.json"
REPO = "github.com/danielyatacoblas/agent-forge"
MACHINE = "CPU-only laptop, no GPU"

QUESTION = "¿Tienen martillos? ¿Cuántos quedan?"


@dataclass
class Step:
    caption: str
    command: str | None = None  # shown on screen
    argv: list[str] | None = None  # actually run (None = card only)
    card: str | None = None  # "intro" or "outro": a full-screen card instead of a command


def steps(model: str, judge: str) -> list[Step]:
    py = sys.executable
    edit = (
        "import pathlib;p=pathlib.Path('tienda/agent.yaml');s=p.read_text('utf-8');"
        "s=s.replace('provider: anthropic','provider: ollama',1)"
        f".replace('id: claude-haiku-5-5','id: {model}',1)"
        ".replace('max_tokens: 2048','max_tokens: 4096',1);"
        "p.write_text(s,'utf-8')"
    )
    fix = (
        "import pathlib,subprocess;p=pathlib.Path('tienda/agent.yaml');"
        "p.write_text(p.read_text('utf-8').replace('  cache: { system: 5m }\\n',''),'utf-8');"
        "subprocess.run(['forge','validate','tienda/agent.yaml'])"
    )
    show_trace = (
        "import json;t=json.load(open('trace.json',encoding='utf-8'));"
        "print('source:',t['source']);"
        "[print(f\"{s['type']:<11} {s['duration_ms']/1000:6.1f} s  \"+"
        "(s['content'][:58].replace(chr(10),' ') or '-')) for s in t['steps']];"
        "m=t['metrics'];print(f\"total {m['latency_ms']/1000:.0f} s  tokens {m['tokens_total']}"
        "  cost ${m['cost_usd_estimated']:.2f}\")"
    )
    return [
        Step("The problem: agents tied to one provider, untested, with surprise costs.",
             card="intro"),
        Step("1. Create an agent from a template (MCP tools included).",
             "forge new tienda --template support-bot",
             ["forge", "new", "tienda", "--template", "support-bot", "--dir", "tienda"]),
        Step("2. Edit agent.yaml: run it on a free local model.",
             f"(edit agent.yaml) provider: ollama  id: {model}",
             [py, "-c", edit]),
        Step("3. Validation knows each provider's capabilities.",
             "forge validate tienda/agent.yaml",
             ["forge", "validate", "tienda/agent.yaml"]),
        Step("Ollama has no prompt caching: remove 'cache', validate again.",
             "(edit agent.yaml) remove cache  &&  forge validate tienda/agent.yaml",
             [py, "-c", fix]),
        Step(f"4. Real run on {model}: it calls the store's MCP tools.",
             f'forge run tienda/agent.yaml -i "{QUESTION}" --trace-out trace.json',
             ["forge", "run", "tienda/agent.yaml", "-i", QUESTION, "--trace-out", "trace.json"]),
        Step("5. The trace: every model and tool call, timed, with its source.",
             "python show_trace.py trace.json",
             [py, "-c", show_trace]),
        Step(f"6. Evals on {model}, judged by {judge} (another model family).",
             f"forge eval tienda/agent.yaml --judge-provider ollama --judge-model {judge}",
             ["forge", "eval", "tienda/agent.yaml",
              "--judge-provider", "ollama", "--judge-model", judge]),
        Step("7. Cost ledger: one row per model call, priced from a dated table.",
             "forge cost",
             ["forge", "cost"]),
        Step("Agent Forge: one agent.yaml, any provider, cost per call.", card="outro"),
    ]  # fmt: skip


def _clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def warm_up(models: list[str], env: dict[str, str]) -> None:
    """Load the models into memory first, so load time is not part of the run."""
    import httpx

    host = env.get("OLLAMA_HOST", "http://localhost:11434")
    host = host if "://" in host else f"http://{host}"
    for model in models:
        t0 = time.perf_counter()
        httpx.post(
            f"{host.rstrip('/')}/api/generate",
            json={"model": model, "prompt": "hola", "stream": False, "keep_alive": "60m",
                  "options": {"num_predict": 1}},
            timeout=1800,
        ).raise_for_status()  # fmt: skip
        print(f"warmed up {model} in {time.perf_counter() - t0:.0f} s", flush=True)


def capture(model: str, judge: str) -> None:
    work = Path(tempfile.mkdtemp(prefix="forge-demo-"))
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("OLLAMA_TIMEOUT", "1800")
    env["COLUMNS"] = "100"
    bin_dir = Path(sys.executable).parent
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    forge = shutil.which("forge", path=env["PATH"]) or "forge"
    warm_up([model, judge], env)
    records: list[dict[str, Any]] = []
    try:
        for step in steps(model, judge):
            rec: dict[str, Any] = {"caption": step.caption, "command": step.command}
            if step.card is not None:
                rec["card"] = step.card
            if step.argv is not None:
                argv = [forge if a == "forge" else a for a in step.argv]
                print(f"$ {step.command}", flush=True)
                t0 = time.perf_counter()
                proc = subprocess.run(
                    argv, cwd=work, env=env, capture_output=True, text=True, encoding="utf-8"
                )
                rec["seconds"] = round(time.perf_counter() - t0, 1)
                rec["exit_code"] = proc.returncode
                rec["output"] = _clean(proc.stdout + proc.stderr).rstrip()
                print(rec["output"][-500:], flush=True)
            records.append(rec)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    data = {
        "model": model,
        "judge": judge,
        "machine": MACHINE,
        "recorded_at": time.strftime("%Y-%m-%d"),
        "steps": records,
    }
    SESSION.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {SESSION}")


# ---------------------------------------------------------------- render

W, H = 1280, 720
FPS = 12
BG = (22, 24, 31)
BAR = (34, 37, 46)
FG = (226, 229, 234)
DIM = (140, 147, 160)
ACCENT = (110, 190, 255)
OK = (120, 210, 140)
BAD = (240, 120, 110)
WARN = (250, 210, 120)
CAPTION_BG = (10, 11, 15)


def _font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    names = ["consolab.ttf" if bold else "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"]
    for name in names:
        for base in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", ""):
            try:
                return ImageFont.truetype(str(Path(base) / name) if base else name, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap(lines: list[str], width: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > width // 2 else width
            out.append(line[:cut])
            line = "    " + line[cut:].lstrip()
        out.append(line)
    return out


def _color(line: str) -> tuple[int, int, int]:
    low = line.lower()
    if line.startswith("$ "):
        return ACCENT
    if line.startswith(("OK ", "OK  ")) or " - passed" in low or "| pass |" in low:
        return OK
    if line.startswith(("FAIL", "error", "  - ")) or " - failed" in low or "| fail |" in low:
        return BAD
    if line.startswith(("[", "source:", "total ", "ts ", "next:")):
        return DIM
    return FG


class Renderer:
    def __init__(self, frames_dir: Path, header: str, scale: int = 1) -> None:
        self.dir = frames_dir
        self.s = scale
        self.w, self.h = W * scale, H * scale
        self.header = header
        self.count = 0
        self.mono = _font(21 * scale)
        self.small = _font(16 * scale)
        self.caption_font = _font(23 * scale, bold=True)
        self.title_font = _font(52 * scale, bold=True)
        self.line_h = 28 * scale
        self.top = 50 * scale
        self.cols = int((self.w - 48 * scale) // self.mono.getlength("M"))
        self.rows = (self.h - self.top - 76 * scale) // self.line_h

    def _base(self, caption: str) -> tuple[Any, Any]:
        from PIL import Image, ImageDraw

        s = self.s
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, self.w, 36 * s], fill=BAR)
        for i, c in enumerate([(240, 100, 90), (240, 190, 80), (110, 200, 110)]):
            d.ellipse([(14 + i * 22) * s, 12 * s, (26 + i * 22) * s, 24 * s], fill=c)
        d.text((90 * s, 9 * s), self.header, font=self.small, fill=DIM)
        d.rectangle([0, self.h - 66 * s, self.w, self.h], fill=CAPTION_BG)
        d.text((24 * s, self.h - 48 * s), caption, font=self.caption_font, fill=(255, 255, 255))
        return img, d

    def _save(self, img: Any, n: int) -> None:
        for _ in range(n):
            img.save(self.dir / f"f{self.count:05d}.png")
            self.count += 1

    def terminal(self, lines: list[str], caption: str, badge: str | None = None) -> Any:
        img, d = self._base(caption)
        s = self.s
        shown = _wrap(lines, self.cols)[-self.rows :]
        for i, line in enumerate(shown):
            d.text((24 * s, self.top + i * self.line_h), line, font=self.mono, fill=_color(line))
        if badge:
            bw = d.textlength(badge, font=self.small) + 24 * s
            d.rounded_rectangle(
                [self.w - bw - 20 * s, 46 * s, self.w - 20 * s, 76 * s], 8 * s, fill=(66, 54, 20)
            )
            d.text((self.w - bw - 8 * s, 52 * s), badge, font=self.small, fill=WARN)
        return img

    def frame(self, lines: list[str], caption: str, badge: str | None = None, n: int = 1) -> None:
        self._save(self.terminal(lines, caption, badge), n)

    def still(self, lines: list[str], caption: str, path: Path, min_rows: int = 0) -> None:
        """One frame, cropped to its content (README screenshots)."""
        from PIL import Image

        full = self.terminal(lines, caption)
        s = self.s
        shown = min(max(len(_wrap(lines, self.cols)), min_rows), self.rows)
        body = min(self.h - 66 * s, max(300 * s, self.top + shown * self.line_h + 24 * s))
        out = Image.new("RGB", (self.w, body + 66 * s), BG)
        out.paste(full.crop((0, 0, self.w, body)), (0, 0))
        out.paste(full.crop((0, self.h - 66 * s, self.w, self.h)), (0, body))
        out.save(path, optimize=True)

    def intro(self, caption: str, seconds: float) -> None:
        img, d = self._base(caption)
        s = self.s
        d.text((80 * s, 120 * s), "Agent Forge", font=self.title_font, fill=ACCENT)
        lines = [
            ("Switching an agent between LLM providers means rewriting it,", FG),
            ("most agents ship without evals, and cost shows up on the bill.", FG),
            ("", FG),
            ("One agent.yaml. Any provider: Claude, Gemini, DeepSeek, Ollama.", OK),
            ("MCP tools, evals with a gate, and the cost of every call.", OK),
            ("", FG),
            (f"This demo: {MACHINE}, local models through Ollama, $0.", DIM),
        ]
        for i, (text, color) in enumerate(lines):
            d.text((80 * s, (220 + i * 38) * s), text, font=self.mono, fill=color)
        self._save(img, int(seconds * FPS))

    def outro(self, caption: str, seconds: float) -> None:
        img, d = self._base(caption)
        s = self.s

        def box(x: int, y: int, w: int, h: int, text: str, color: tuple[int, int, int]) -> None:
            d.rounded_rectangle([x * s, y * s, (x + w) * s, (y + h) * s], 10 * s,
                                outline=color, width=2 * s, fill=(30, 33, 42))  # fmt: skip
            tw = d.textlength(text, font=self.small)
            d.text(((x + w / 2) * s - tw / 2, (y + h / 2 - 10) * s), text, font=self.small,
                   fill=FG)  # fmt: skip

        def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
            d.line([x1 * s, y1 * s, x2 * s, y2 * s], fill=DIM, width=2 * s)
            d.polygon([(x2 * s, y2 * s), ((x2 - 10) * s, (y2 - 6) * s),
                       ((x2 - 10) * s, (y2 + 6) * s)], fill=DIM)  # fmt: skip

        d.text((60 * s, 56 * s), "Architecture", font=self.caption_font, fill=ACCENT)
        box(40, 210, 170, 56, "agent.yaml", ACCENT)
        box(260, 210, 210, 56, "spec + JSON Schema", ACCENT)
        box(520, 190, 200, 96, "runtime loop", OK)
        arrow(210, 238, 258, 238)
        arrow(470, 238, 518, 238)
        providers = ["Claude (API, Vertex)", "Gemini (Vertex)", "DeepSeek (Vertex MaaS)",
                     "Ollama (local)", "fake (tests)"]  # fmt: skip
        for i, name in enumerate(providers):
            y = 90 + i * 58
            box(820, y, 260, 46, name, (190, 150, 250))
            arrow(720, 238, 818, y + 23)
        extras = ["MCP tools", "guardrails", "traces + OTel", "cost ledger", "evals + gate"]
        bus_y = 392
        d.line([620 * s, 286 * s, 620 * s, bus_y * s], fill=DIM, width=2 * s)
        d.line([140 * s, bus_y * s, 1116 * s, bus_y * s], fill=DIM, width=2 * s)
        for i, name in enumerate(extras):
            x = 40 + i * 244
            d.line([(x + 100) * s, bus_y * s, (x + 100) * s, 418 * s], fill=DIM, width=2 * s)
            box(x, 420, 200, 50, name, WARN)
        d.text((60 * s, 540 * s), REPO, font=self.title_font, fill=FG)
        self._save(img, int(seconds * FPS))


def render(mp4: Path, gif: Path) -> None:
    session = json.loads(SESSION.read_text(encoding="utf-8"))
    header = f"agent-forge  ·  {session['machine']}  ·  Ollama {session['model']}  ·  $0"
    frames = Path(tempfile.mkdtemp(prefix="forge-frames-"))
    r = Renderer(frames, header)
    screen: list[str] = []
    try:
        for step in session["steps"]:
            caption = step["caption"]
            if step.get("card") == "intro":
                r.intro(caption, 7.5)
                continue
            if step.get("card") == "outro":
                r.outro(caption, 9.0)
                continue
            cmd = f"$ {step['command']}"
            for k in range(0, len(cmd) + 1, 4):  # typing
                r.frame([*screen, cmd[:k]], caption)
            screen.append(cmd)
            secs = float(step.get("seconds", 0))
            if secs > 5:  # local inference: compress the wait, show the real time
                for k in range(FPS * 2):
                    shown = secs * (k + 1) / (FPS * 2)
                    r.frame(screen, caption, badge=f"{MACHINE} · real time {shown:5.0f} s")
            out_lines = str(step.get("output", "")).splitlines()
            per_line = 1 if len(out_lines) > 12 else 2
            for line in out_lines:
                screen.append(line)
                r.frame(screen, caption, n=per_line)
            note = f"took {secs:.0f} s on {MACHINE}" if secs > 5 else None
            r.frame(screen, caption, badge=note, n=int(FPS * 4.5))
            screen.append("")
            screen = screen[-8:]
        _encode(frames, mp4, gif)
    finally:
        shutil.rmtree(frames, ignore_errors=True)


SCREENS = {  # name: (command substring, caption); the first matching step is used
    "validate": ("forge validate", "Validation knows each provider's capabilities"),
    "run": ("forge run", "Real local run: the model calls MCP tools"),
    "trace": ("show_trace", "Trace: every model and tool call, timed, with its source"),
    "eval": ("forge eval", "Evals on the local model, judged by another model family"),
    "cost": ("forge cost", "Cost ledger: USD per call from a dated price table"),
}


def screens() -> None:
    """Write docs/screens/*.png at 2x and docs/showcase.png (aspect ratio kept)."""
    from PIL import Image

    session = json.loads(SESSION.read_text(encoding="utf-8"))
    header = f"agent-forge  ·  {session['machine']}  ·  Ollama {session['model']}  ·  $0"
    out_dir = ROOT / "docs" / "screens"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="forge-screens-"))
    r = Renderer(tmp, header, scale=2)
    written: dict[str, Path] = {}
    chosen: dict[str, tuple[list[str], str]] = {}
    for name, (needle, caption) in SCREENS.items():
        matches = [s for s in session["steps"] if needle in str(s.get("command") or "")]
        if matches:
            step = matches[0]
            chosen[name] = ([f"$ {step['command']}", *str(step.get("output", "")).splitlines()],
                            caption)  # fmt: skip
    # Same height for every screenshot, so the showcase panels line up.
    rows = max(len(_wrap(lines, r.cols)) for lines, _ in chosen.values()) if chosen else 0
    try:
        for name, (lines, caption) in chosen.items():
            path = out_dir / f"{name}.png"
            r.still(lines, caption, path, min_rows=rows)
            written[name] = path
            print(f"wrote {path}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    picks = [Image.open(written[n]) for n in ("validate", "trace", "eval") if n in written]
    if not picks:
        return
    factor = 0.5  # 2x stills -> 1x panels; same factor on both axes keeps the aspect ratio
    tiles = [
        t.resize((round(t.width * factor), round(t.height * factor)), Image.Resampling.LANCZOS)
        for t in picks
    ]
    gap = 24
    width = sum(t.width for t in tiles) + gap * (len(tiles) + 1)
    height = max(t.height for t in tiles) + 2 * gap
    canvas = Image.new("RGB", (width, height), (12, 13, 17))
    x = gap
    for tile in tiles:
        canvas.paste(tile, (x, gap))
        x += tile.width + gap
    showcase = ROOT / "docs" / "showcase.png"
    canvas.save(showcase, optimize=True)
    print(f"wrote {showcase} ({canvas.width}x{canvas.height})")


def _encode(frames: Path, mp4: Path, gif: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    pattern = str(frames / "f%05d.png")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
         "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", str(mp4)],
        check=True,
    )  # fmt: skip
    total = len(list(frames.glob("*.png"))) / FPS
    speed = max(1.0, total / 29.0)  # GIF stays under 30 s
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
         f"setpts=PTS/{speed:.3f},fps=10,scale=960:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer",
         str(gif)],
        check=True,
    )  # fmt: skip
    print(f"mp4 {total:.0f} s -> {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")
    print(f"gif {total / speed:.0f} s (x{speed:.1f}) -> {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the Agent Forge demo video.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture", help="run the commands and save the session")
    cap.add_argument("--model", default="qwen3:4b", help="Ollama model for the agent")
    cap.add_argument("--judge", default="llama3.2:3b", help="Ollama model for the eval judge")
    sub.add_parser("render", help="render docs/media/demo.mp4 and demo.gif")
    sub.add_parser("screens", help="render docs/screens/*.png and docs/showcase.png")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.model, args.judge)
    elif args.cmd == "screens":
        screens()
    else:
        render(MEDIA / "demo.mp4", MEDIA / "demo.gif")


if __name__ == "__main__":
    main()
