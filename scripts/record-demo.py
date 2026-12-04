"""Record the Agent Forge demo video from real command runs. No paid API is called.

Two stages:

    python scripts/record-demo.py capture   # runs the commands, saves docs/media/demo-session.json
    python scripts/record-demo.py render    # draws frames, writes docs/media/demo.mp4 and demo.gif
    python scripts/record-demo.py screens   # docs/screens/*.png and docs/showcase.png

`capture` runs every command for real in a temporary folder: `forge new`, an edit of
agent.yaml, `forge validate`, `forge run` on a local Ollama model (default qwen3:4b),
`forge eval` with the offline fake agent and judge, and `forge cost`. Local inference is
slow, so long waits are shown compressed, with the real duration on screen.

`render` needs Pillow (dev dependency) and ffmpeg on PATH.

Environment: run inside the project environment (`uv run python scripts/record-demo.py ...`).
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

QUESTION = "¿Tienen martillos? ¿Cuántos quedan?"


@dataclass
class Step:
    caption: str
    command: str | None = None  # shown on screen
    argv: list[str] | None = None  # actually run (None = card only)
    card: list[str] | None = None  # full-screen text instead of a command


def steps(model: str) -> list[Step]:
    py = sys.executable
    edit = (
        "import re,pathlib;p=pathlib.Path('tienda/agent.yaml');s=p.read_text('utf-8');"
        "s=s.replace('provider: anthropic','provider: ollama',1)"
        f".replace('id: claude-haiku-5-5','id: {model}',1)"
        ".replace('max_tokens: 2048','max_tokens: 4096',1);"
        "p.write_text(s,'utf-8')"
    )
    fix = (
        "import pathlib;p=pathlib.Path('tienda/agent.yaml');"
        "p.write_text(p.read_text('utf-8').replace('  cache: { system: 5m }\\n',''),'utf-8')"
    )
    show_trace = (
        "import json;t=json.load(open('trace.json',encoding='utf-8'));"
        "print('source:',t['source']);"
        "[print(f\"{s['type']:<11} {s['duration_ms']:>7} ms  \"+"
        "(s['content'][:60].replace(chr(10),' ') or '-')) for s in t['steps']];"
        "m=t['metrics'];print('latency_ms:',m['latency_ms'],' ttft_ms:',m['ttft_ms'],"
        "' tokens:',m['tokens_total'],' usd:',m['cost_usd_estimated']);"
        "e=m.get('equivalent_cost');"
        "e and print('estimate if it were',e['model']+':',f\"${e['cost_usd_estimated']:.6f}\")"
    )
    return [
        Step(
            "Agent Forge: one agent.yaml, any provider, cost per call.",
            card=[
                "Agent Forge",
                "",
                "Declare an agent once in agent.yaml.",
                "Run it on Claude, Gemini or DeepSeek (Vertex or Ollama).",
                "Give it MCP tools, gate it with evals, see the cost of every call.",
                "",
                "This demo runs locally at $0: Ollama + the offline fake judge.",
            ],
        ),
        Step(
            "1. Create an agent from a template (MCP tools included).",
            "forge new tienda --template support-bot",
            ["forge", "new", "tienda", "--template", "support-bot", "--dir", "tienda"],
        ),
        Step(
            "2. Edit agent.yaml: run it on a free local model.",
            f"(edit) model: provider ollama, id {model}, max_tokens 4096",
            [py, "-c", edit],
        ),
        Step(
            "3. Validation knows each provider's capabilities.",
            "forge validate tienda/agent.yaml",
            ["forge", "validate", "tienda/agent.yaml"],
        ),
        Step(
            "Ollama has no prompt caching: remove 'cache' and validate again.",
            "(edit) remove model.cache  &&  forge validate tienda/agent.yaml",
            [
                py,
                "-c",
                fix + ";import subprocess;subprocess.run(['forge','validate','tienda/agent.yaml'])",
            ],
        ),
        Step(
            f"4. Run it: {model} calls the store's MCP tools (real local run).",
            f'forge run tienda/agent.yaml -i "{QUESTION}" --trace-out trace.json',
            ["forge", "run", "tienda/agent.yaml", "-i", QUESTION, "--trace-out", "trace.json"],
        ),
        Step(
            "5. The trace: every model call and tool call, timed, with an honest source.",
            "python show_trace.py trace.json",
            [py, "-c", show_trace],
        ),
        Step(
            "6. Evals: deterministic checks + judge + gate (offline fake agent and judge).",
            "forge eval tienda/agent.yaml --provider fake --judge-provider fake",
            [
                "forge",
                "eval",
                "tienda/agent.yaml",
                "--provider",
                "fake",
                "--judge-provider",
                "fake",
            ],
        ),
        Step(
            "7. Cost ledger: USD per call, priced from a dated price table.",
            "forge cost",
            ["forge", "cost"],
        ),
        Step(
            "Architecture",
            card=[
                "agent.yaml -> spec + JSON Schema -> runtime loop",
                "  runtime -> adapters: Claude | Gemini | DeepSeek (Vertex, Ollama) | fake",
                "  runtime -> MCP client -> MCP servers (stdio, HTTP)",
                "  runtime -> guardrails: steps, USD cap, hosts, approval",
                "  runtime -> traces + OpenTelemetry, cost ledger",
                "  evals -> checks + LLM judge + gate (exit code)",
                "",
                "Paid providers: implemented, tested with mocks, pending a funded run.",
                "github.com/danielyatacoblas/agent-forge",
            ],
        ),
    ]


def _clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def capture(model: str) -> None:
    work = Path(tempfile.mkdtemp(prefix="forge-demo-"))
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("OLLAMA_TIMEOUT", "900")
    env["COLUMNS"] = "100"
    bin_dir = Path(sys.executable).parent
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    forge = shutil.which("forge", path=env["PATH"]) or "forge"
    records: list[dict[str, Any]] = []
    try:
        for step in steps(model):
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
                print(rec["output"][-400:], flush=True)
            records.append(rec)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    data = {"model": model, "recorded_at": time.strftime("%Y-%m-%d"), "steps": records}
    SESSION.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {SESSION}")


# ---------------------------------------------------------------- render

W, H = 1280, 720
FPS = 12
BG = (24, 26, 33)
FG = (220, 223, 228)
DIM = (130, 136, 148)
ACCENT = (110, 190, 255)
OK = (120, 210, 140)
BAD = (240, 120, 110)
CAPTION_BG = (12, 13, 17)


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
    if line.startswith(("OK ", "OK  ")) or "passed" in low:
        return OK
    if line.startswith(("FAIL", "error", "  - ")) or "failed" in low:
        return BAD
    if line.startswith(("[", "  steps=", "source:", "latency_ms")):
        return DIM
    return FG


class Renderer:
    def __init__(self, frames_dir: Path) -> None:
        self.dir = frames_dir
        self.count = 0
        self.mono = _font(17)
        self.caption_font = _font(22, bold=True)
        self.title_font = _font(40, bold=True)
        self.line_h = 22
        self.cols = 104
        self.rows = (H - 120) // self.line_h

    def frame(self, lines: list[str], caption: str, badge: str | None = None, n: int = 1) -> None:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 34], fill=(36, 39, 48))
        for i, c in enumerate([(240, 100, 90), (240, 190, 80), (110, 200, 110)]):
            d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
        d.text((90, 8), "agent-forge demo  |  local, $0", font=self.mono, fill=DIM)
        shown = _wrap(lines, self.cols)[-self.rows :]
        for i, line in enumerate(shown):
            d.text((24, 48 + i * self.line_h), line, font=self.mono, fill=_color(line))
        if badge:
            bw = d.textlength(badge, font=self.mono) + 24
            d.rounded_rectangle([W - bw - 20, 44, W - 20, 74], 8, fill=(60, 50, 20))
            d.text((W - bw - 8, 50), badge, font=self.mono, fill=(250, 210, 120))
        d.rectangle([0, H - 64, W, H], fill=CAPTION_BG)
        d.text((24, H - 48), caption, font=self.caption_font, fill=(255, 255, 255))
        for _ in range(n):
            img.save(self.dir / f"f{self.count:05d}.png")
            self.count += 1

    def still(self, lines: list[str], caption: str, path: Path) -> None:
        """One frame, cropped to its content, saved to `path` (README screenshots)."""
        from PIL import Image

        before = self.count
        self.frame(lines, caption)
        frame_path = self.dir / f"f{before:05d}.png"
        self.count = before
        full = Image.open(frame_path)
        shown = min(len(_wrap(lines, self.cols)), self.rows)
        body = min(H - 64, max(260, 48 + shown * self.line_h + 24))
        out = Image.new("RGB", (W, body + 64), BG)
        out.paste(full.crop((0, 0, W, body)), (0, 0))
        out.paste(full.crop((0, H - 64, W, H)), (0, body))
        out.save(path, optimize=True)
        full.close()
        frame_path.unlink()

    def card(self, lines: list[str], caption: str, seconds: float) -> None:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        y = 140
        for i, line in enumerate(lines):
            font = self.title_font if i == 0 else self.mono
            d.text((80, y), line, font=font, fill=ACCENT if i == 0 else FG)
            y += 64 if i == 0 else 30
        d.rectangle([0, H - 64, W, H], fill=CAPTION_BG)
        d.text((24, H - 48), caption, font=self.caption_font, fill=(255, 255, 255))
        for _ in range(int(seconds * FPS)):
            img.save(self.dir / f"f{self.count:05d}.png")
            self.count += 1


def render(mp4: Path, gif: Path) -> None:
    session = json.loads(SESSION.read_text(encoding="utf-8"))
    frames = Path(tempfile.mkdtemp(prefix="forge-frames-"))
    r = Renderer(frames)
    screen: list[str] = []
    try:
        for step in session["steps"]:
            caption = step["caption"]
            if "card" in step:
                r.card(step["card"], caption, 5.0)
                screen = []
                continue
            cmd = f"$ {step['command']}"
            for k in range(0, len(cmd) + 1, 3):  # typing
                r.frame([*screen, cmd[:k]], caption)
            screen.append(cmd)
            secs = float(step.get("seconds", 0))
            if secs > 3:  # long local inference: compress, show the real time
                for k in range(FPS * 2):
                    shown = secs * (k + 1) / (FPS * 2)
                    r.frame(screen, caption, badge=f"running... {shown:5.1f} s (sped up)")
            out_lines = str(step.get("output", "")).splitlines()
            for line in out_lines:
                screen.append(line)
                r.frame(screen, caption, n=2 if len(out_lines) < 25 else 1)
            note = f"took {secs:.1f} s" + (" of local CPU" if secs > 3 else "")
            r.frame(screen, caption, badge=note, n=int(FPS * 3.5))
            screen.append("")
            screen = screen[-12:]
        _encode(frames, mp4, gif)
    finally:
        shutil.rmtree(frames, ignore_errors=True)


SCREENS = {  # name: (command substring, caption); the first matching step is used
    "validate": ("forge validate", "Validation knows each provider's capabilities"),
    "run": ("forge run", "Real local run: the model calls MCP tools"),
    "trace": ("show_trace", "Trace: every model and tool call, timed, honest source"),
    "eval": ("forge eval", "Evals: checks + judge + gate with exit code"),
    "cost": ("forge cost", "Cost ledger: USD per call from a dated price table"),
}


def screens() -> None:
    """Write docs/screens/*.png from the saved session, and docs/showcase.png."""
    from PIL import Image

    session = json.loads(SESSION.read_text(encoding="utf-8"))
    out_dir = ROOT / "docs" / "screens"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="forge-screens-"))
    r = Renderer(tmp)
    written: dict[str, Path] = {}
    try:
        for name, (needle, caption) in SCREENS.items():
            matches = [s for s in session["steps"] if needle in str(s.get("command") or "")]
            if not matches:
                continue
            step = matches[0]
            lines = [f"$ {step['command']}", *str(step.get("output", "")).splitlines()]
            path = out_dir / f"{name}.png"
            r.still(lines, caption, path)
            written[name] = path
            print(f"wrote {path}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    picks = [written[n] for n in ("validate", "trace", "eval") if n in written]
    if picks:
        tiles = [Image.open(p).resize((W // 2, H // 2)) for p in picks]
        gap = 16
        canvas = Image.new(
            "RGB", (len(tiles) * (W // 2) + (len(tiles) + 1) * gap, H // 2 + 2 * gap), (12, 13, 17)
        )
        for i, tile in enumerate(tiles):
            canvas.paste(tile, (gap + i * (W // 2 + gap), gap))
        showcase = ROOT / "docs" / "showcase.png"
        canvas.save(showcase, optimize=True)
        print(f"wrote {showcase}")


def _encode(frames: Path, mp4: Path, gif: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    pattern = str(frames / "f%05d.png")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
         "-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", str(mp4)],
        check=True,
    )  # fmt: skip
    total = len(list(frames.glob("*.png"))) / FPS
    speed = max(1.0, total / 28.0)  # GIF must stay under 30 s
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
         f"setpts=PTS/{speed:.3f},fps=8,scale=960:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer",
         str(gif)],
        check=True,
    )  # fmt: skip
    print(f"mp4 {total:.0f} s -> {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")
    print(f"gif x{speed:.1f} -> {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the Agent Forge demo video.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture", help="run the commands and save the session")
    cap.add_argument("--model", default="qwen3:4b", help="Ollama model for forge run")
    sub.add_parser("render", help="render docs/media/demo.mp4 and demo.gif")
    sub.add_parser("screens", help="render docs/screens/*.png and docs/showcase.png")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.model)
    elif args.cmd == "screens":
        screens()
    else:
        render(MEDIA / "demo.mp4", MEDIA / "demo.gif")


if __name__ == "__main__":
    main()
