"""Shared terminal palette and display-cell helpers."""

import os

from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

# Inline Markdown colours are shared with --classic.
ACCENT = "#58cfc0"
AMBER = "#e0af68"
GOLD = "#ffca67"
RULE = "#b78146"
META = "#cbc0b1"
GREEN = "#8bdac1"
RED = "#f7768e"
TOKENS = {
    "": "bg:#1e1c20 #fff3de",
    "accent": "bold " + GOLD,
    "inspector": META,
    "inspector.heading": GOLD,
    "meta": META,
    "rule": RULE,
    "positive": GREEN,
    "negative": RED,
    "warning": AMBER,
    "status": "bg:#2c2c3d #fff3de",
    "completion-menu": "bg:#2c2c3d #fff3de",
    "completion-menu.completion": "bg:#2c2c3d #fff3de",
    "completion-menu.completion.current": "bg:#493b2c bold #fff3de",
    "completion-menu.meta.completion": "bg:#2c2c3d " + META,
    "completion-menu.meta.completion.current": "bg:#493b2c " + GOLD,
    "selected": "bg:#493b2c bold " + GOLD,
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
