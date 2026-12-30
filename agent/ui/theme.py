"""Shared terminal palette and display-cell helpers."""

import os

from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

ACCENT = "#58cfc0"
AMBER = "#e0af68"
RULE = "#3b5563"
META = "#7c8b9c"
GREEN = "#9ece6a"
RED = "#f7768e"
TOKENS = {
    "": "bg:#13171e #e6edf3",
    "accent": "bold " + ACCENT,
    "inspector": "#b8c4d0",
    "inspector.heading": ACCENT,
    "inspector.tree": "dim #9aa8b8",
    "inspector.tree.dir": "dim #a8b7c7",
    "inspector.tree.touched": "#d5e0ea",
    "inspector.tree.selected": "bg:#24303c #e6edf3",
    "meta": META,
    "rule": RULE,
    "positive": GREEN,
    "negative": RED,
    "warning": AMBER,
    "frame.border": RULE,
    "frame.label": "bold " + ACCENT,
    "completion-menu": "bg:#1c2330 #e6edf3",
    "completion-menu.completion": "bg:#1c2330 #e6edf3",
    "completion-menu.completion.current": "bg:#334452 bold #e6edf3",
    "completion-menu.meta.completion": "bg:#1c2330 " + META,
    "completion-menu.meta.completion.current": "bg:#334452 " + ACCENT,
    "selected": "bg:#334452 bold " + ACCENT,
    "step": "bg:#1c2330",
}


def no_color() -> bool:
    return bool(os.environ.get("NO_COLOR"))


def style() -> Style:
    return Style.from_dict({} if no_color() else TOKENS)


def clip(text: str, width: int) -> str:
    if get_cwidth(text) <= width:
        return text
    used = 0
    for i, ch in enumerate(text):
        used += get_cwidth(ch)
        if used >= width:
            return text[:i] + "…"
    return text
