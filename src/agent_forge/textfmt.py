"""Terminal output for model answers: render Markdown on a TTY, plain text otherwise."""

from __future__ import annotations

import re
import sys

_EMPHASIS = [
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),
    (re.compile(r"__(.+?)__", re.S), r"\1"),
    (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"), r"\1"),
    (re.compile(r"`([^`\n]+)`"), r"\1"),
]
_HEADING = re.compile(r"^#{1,6}\s+", re.M)
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def plain_text(markdown: str) -> str:
    """Strip inline Markdown (bold, italics, code, headings, links) for plain terminals."""
    text = _HEADING.sub("", markdown)
    text = _LINK.sub(r"\1 (\2)", text)
    for pattern, repl in _EMPHASIS:
        text = pattern.sub(repl, text)
    return text


def print_answer(text: str, *, raw: bool = False) -> None:
    """Print a model answer: as-is with `raw`, rendered on a TTY, plain text otherwise."""
    if raw:
        print(text)
        return
    if sys.stdout.isatty():
        from rich.console import Console
        from rich.markdown import Markdown

        Console().print(Markdown(text))
        return
    print(plain_text(text))
