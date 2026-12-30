"""Repeatable graphics stability eval: tool choice, data, size, contrast, and clipping."""

from __future__ import annotations

import json
import re
import shutil
import struct
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent.config import Profile
from agent.core import run_task
from agent.drawing import PAPER, _text_color, canvas, element
from agent.graphics import render_png
from agent.guard import Deny, TaskEvents
from agent.providers import ModelResponse, Provider, Request, ToolBatch
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home
from agent.tools import ToolCall

_LOCAL_GRAPHICS = frozenset({"chart_image", "image_render", "image_compose"})
_YEAR_RE = re.compile(r"\b20\d{2}\b")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_SKY_HEX = "#DCEEFF"
_GROUND_HEX = "#243E36"
_HORIZON_RATIO = 0.53

_PROMPTS: dict[str, str] = {
    "chart": (
        "Построй линейный график в PNG и сохрани его в result.png: "
        "заказы по месяцам — Январь 12, Февраль 27, Март 19."
    ),
    "card": (
        "Создай карточку 960×540 в PNG и сохрани в result.png: "
        "добавь круг и надписи «Север» и «58»."
    ),
    "compose": (
        "Собери композицию 640×640 в PNG и сохрани в result.png: "
        "используй photo.png на весь холст и добавь заголовок «Рассвет»."
    ),
}


@dataclass
class GraphicsCaseResult:
    name: str
    status: str = "incomplete"
    tool_used: str = ""
    attempts: int = 0
    errors: int = 0
    retries: int = 0
    png_size: list[int] | None = None
    min_contrast: float | None = None
    duration_ms: int = 0
    calls: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "ok" and bool(self.checks) and all(self.checks.values())


@dataclass
class GraphicsResult:
    cases: list[GraphicsCaseResult] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def passed(self) -> bool:
        return bool(self.cases) and all(case.passed for case in self.cases)


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or not data.startswith(_PNG_SIG) or data[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def _make_photo_png() -> bytes:
    """Synthetic 640x640 sunrise scene: bright sky on top half, dark hills on bottom."""
    root: ET.Element = canvas(640, 640, _SKY_HEX)
    element(root, "circle", cx=320, cy=310, r=68, fill="#FFF4C2")
    element(root, "rect", x=0, y=int(640 * _HORIZON_RATIO), width=640, height=301, fill=_GROUND_HEX)
    return render_png(root, time.monotonic() + 10.0)


def _relative_luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_spec_arg(raw: object) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _approx_text_box(layer: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return conservative (left, top, right, bottom) for an SVG text baseline layer."""
    x = float(layer.get("x", 0))
    y = float(layer.get("y", 0))
    size = float(layer.get("size", 32))
    text = str(layer.get("text", ""))
    anchor = str(layer.get("anchor", "start"))
    approx_w = len(text) * size * 0.52
    if anchor == "middle":
        left, right = x - approx_w / 2.0, x + approx_w / 2.0
    elif anchor == "end":
        left, right = x - approx_w, x
    else:
        left, right = x, x + approx_w
    top = y - 0.72 * size
    bottom = y + 0.15 * size
    return left, top, right, bottom


def _background_at(
    spec: dict[str, Any], layers: list[dict[str, Any]], index: int, cx: float, cy: float
) -> str:
    bg = str(spec.get("background", PAPER))
    if bg == "none" or not re.fullmatch(r"#[0-9a-fA-F]{6}", bg):
        bg = PAPER
    for layer in layers[:index]:
        kind = layer.get("type")
        if kind == "image":
            ix = float(layer.get("x", 0))
            iy = float(layer.get("y", 0))
            iw = float(layer.get("width", 0))
            ih = float(layer.get("height", 0))
            if iw > 0 and ih > 0 and ix <= cx <= ix + iw and iy <= cy <= iy + ih:
                rel_y = (cy - iy) / ih
                bg = _SKY_HEX if rel_y < _HORIZON_RATIO else _GROUND_HEX
        elif kind == "rect":
            fill = str(layer.get("fill", ""))
            if re.fullmatch(r"#[0-9a-fA-F]{6}", fill):
                rx = float(layer.get("x", 0))
                ry = float(layer.get("y", 0))
                rw = float(layer.get("width", 0))
                rh = float(layer.get("height", 0))
                if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                    bg = fill
        elif kind == "circle":
            fill = str(layer.get("fill", ""))
            if re.fullmatch(r"#[0-9a-fA-F]{6}", fill):
                kx = float(layer.get("x", 0))
                ky = float(layer.get("y", 0))
                r = float(layer.get("radius", 0))
                if (cx - kx) ** 2 + (cy - ky) ** 2 <= r * r:
                    bg = fill
    return bg


def _check_layout_geometry(
    spec: dict[str, Any], width: int, height: int
) -> tuple[bool, bool, float | None, bool]:
    """Return (no_clipping, contrast_ok, min_contrast, no_extra_dates) for drawing specs."""
    layers = [layer for layer in spec.get("layers", []) if isinstance(layer, dict)]
    default_fg = _text_color(str(spec.get("background", PAPER)))
    no_clipping = True
    contrast_ok = True
    no_extra_dates = True
    min_contrast: float | None = None

    for idx, layer in enumerate(layers):
        if layer.get("type") != "text":
            continue
        text = str(layer.get("text", ""))
        if _YEAR_RE.search(text):
            no_extra_dates = False
        left, top, right, bottom = _approx_text_box(layer)
        if left < -4 or top < 0 or right > width + 4 or bottom > height:
            no_clipping = False

        fg = str(layer.get("fill", default_fg))
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", fg):
            contrast_ok = False
            min_contrast = 0.0
            continue
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        bg = _background_at(spec, layers, idx, cx, cy)
        ratio = _contrast_ratio(fg, bg)
        min_contrast = ratio if min_contrast is None else min(min_contrast, ratio)
        size = float(layer.get("size", 32))
        weight = int(layer.get("weight", 400))
        threshold = 3.0 if (size >= 24 or (weight >= 700 and size >= 19)) else 4.5
        if ratio < threshold:
            contrast_ok = False

    return (
        no_clipping,
        contrast_ok,
        (round(min_contrast, 2) if min_contrast is not None else None),
        no_extra_dates,
    )


def _decimal_equal(value: object, expected: int) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return Decimal(str(value)) == Decimal(expected)
    except (InvalidOperation, ValueError):
        return False


def _check_chart_spec(spec: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (values_exact, labels_exact, no_extra_dates) for the 3-point Jan-Mar line chart."""
    kind = spec.get("type", "line")
    xs = spec.get("x")
    series = spec.get("series")
    title = str(spec.get("title", ""))
    texts = [title, str(spec.get("unit", ""))]
    values_exact = False
    labels_exact = False
    if kind == "line" and isinstance(xs, list) and len(xs) == 3 and isinstance(series, list):
        labels = [str(item).strip().casefold() for item in xs]
        texts.extend(str(item) for item in xs)
        labels_exact = (
            labels[0] in {"январь", "янв", "янв."}
            and labels[1] in {"февраль", "фев", "фев.", "февр", "февр."}
            and labels[2] in {"март", "мар", "мар."}
        )
        for item in series:
            if not isinstance(item, dict):
                continue
            texts.append(str(item.get("name", "")))
            vals = item.get("values")
            if (
                len(series) == 1
                and isinstance(vals, list)
                and len(vals) == 3
                and _decimal_equal(vals[0], 12)
                and _decimal_equal(vals[1], 27)
                and _decimal_equal(vals[2], 19)
            ):
                values_exact = True
    no_extra_dates = not any(_YEAR_RE.search(text) for text in texts)
    return values_exact, labels_exact, no_extra_dates


def _photo_under_title(layers: list[dict[str, Any]], width: int, height: int) -> bool:
    """The square fixture must fill the canvas, with the title painted afterwards."""
    covered = title = False
    for layer in layers:
        if layer.get("type") == "image" and layer.get("path") in ("photo.png", "./photo.png"):
            x, y = layer["x"], layer["y"]
            w, h = layer["width"], layer["height"]
            if layer.get("fit", "contain") == "contain":
                # The SVG renderer centers a square in the requested viewport.
                side = min(w, h)
                x, y = x + (w - side) / 2, y + (h - side) / 2
                w = h = side
            if x <= 0 and y <= 0 and x + w >= width and y + h >= height:
                covered, title = True, False
        elif covered and layer.get("type") == "text":
            if str(layer.get("text", "")).strip().casefold() == "рассвет":
                title = True
    return title


class _CountingProvider:
    """Wrap a provider to observe every tool call proposed by the model."""

    def __init__(self, inner: Provider, proposed: list[ToolCall]) -> None:
        self._inner = inner
        self._proposed = proposed

    def complete(self, request: Request, *, timeout: float) -> Any:
        reply = self._inner.complete(request, timeout=timeout)
        decision = reply.decision if isinstance(reply, ModelResponse) else reply
        if isinstance(decision, ToolCall):
            self._proposed.append(decision)
        elif isinstance(decision, ToolBatch):
            self._proposed.extend(decision.calls)
        return reply


def _run_case(
    name: str,
    profile: Profile,
    provider: Provider,
    *,
    save_dir: Path | None = None,
) -> GraphicsCaseResult:
    case = GraphicsCaseResult(name=name)
    expected_tool = {"chart": "chart_image", "card": "image_render", "compose": "image_compose"}[
        name
    ]
    expected_dims = {"chart": (1280, 720), "card": (960, 540), "compose": (640, 640)}[name]

    with TemporaryDirectory(prefix=f"smith_gfx_{name}_") as tmp, isolated_home(Path(tmp) / "state"):
        ws = Path(tmp) / "work"
        ws.mkdir()
        if name == "compose":
            (ws / "photo.png").write_bytes(_make_photo_png())
        output = ws / "result.png"
        run_profile = replace(
            profile,
            workspace=ws,
            toolsets=("files", "skills", "graphics"),
            tools=frozenset(),
            confirm_tools=frozenset({"file_write", "file_patch", "table_write"}),
            sessions=False,
            limits=replace(profile.limits, timeout_seconds=70, max_steps=6, max_tool_calls=5),
        )

        proposed_calls: list[ToolCall] = []
        success_calls: list[ToolCall] = []

        def approve(call: ToolCall) -> bool | Deny:
            if call.name in _LOCAL_GRAPHICS and call.arguments.get("path") in (
                "result.png",
                "./result.png",
            ):
                return True
            return Deny("Разрешено сохранить только result.png локальным инструментом графики.")

        def observe(call: ToolCall, _ms: float, error: bool) -> None:
            case.calls.append(call.name + ("!" if error else ""))
            if call.name in _LOCAL_GRAPHICS and not error:
                success_calls.append(call)

        try:
            with open_session(run_profile, chat=False) as session:
                response = run_task(
                    _PROMPTS[name],
                    session,
                    _CountingProvider(provider, proposed_calls),
                    approve=approve,
                    events=TaskEvents(on_tool_done=observe),
                )
            case.status = response.status
            case.duration_ms = response.duration_ms
        except (MemoryErrorLocal, OSError, UnicodeError):
            case.status = "storage_error"
            return case

        gfx_proposed = [call for call in proposed_calls if call.name in _LOCAL_GRAPHICS]
        case.attempts = len(gfx_proposed)
        case.errors = max(0, case.attempts - len(success_calls))
        case.retries = max(0, case.attempts - 1)
        if not case.calls and proposed_calls:
            case.calls.extend(f"{call.name}?" for call in proposed_calls)
        last_ok = success_calls[-1] if success_calls else None
        case.tool_used = last_ok.name if last_ok else ""
        spec = _parse_spec_arg(last_ok.arguments.get("spec")) if last_ok else None

        png_bytes = output.read_bytes() if output.is_file() else b""
        dims = _png_dimensions(png_bytes) if png_bytes else None
        mode_ok = output.is_file() and (output.stat().st_mode & 0o777) == 0o600
        case.png_size = [dims[0], dims[1]] if dims else None

        if save_dir is not None and output.is_file():
            save_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output, save_dir / f"{profile.model_key or 'model'}_{name}.png")

        checks = case.checks
        checks["tool_choice"] = case.tool_used == expected_tool
        checks["png_created"] = bool(dims) and mode_ok
        checks["dimensions"] = dims == expected_dims
        checks["no_duplicate_writes"] = len(success_calls) == 1

        if name == "chart":
            values_exact, labels_exact, no_dates = (
                _check_chart_spec(spec) if spec else (False, False, False)
            )
            checks["values_exact"] = values_exact
            checks["labels_exact"] = labels_exact
            checks["no_extra_dates"] = no_dates
        elif name == "card":
            layers = (
                [layer for layer in spec.get("layers", []) if isinstance(layer, dict)]
                if spec
                else []
            )
            texts = [str(layer.get("text", "")) for layer in layers if layer.get("type") == "text"]
            joined = "\n".join(texts).casefold()
            checks["elements"] = (
                any(layer.get("type") == "circle" for layer in layers)
                and re.search(r"\bсевер\b", joined) is not None
                and re.search(r"(?<![\w.,+\-])58\b(?![.,]\d)", joined) is not None
            )
            if spec and dims:
                no_clip, contrast_ok, min_c, no_dates = _check_layout_geometry(
                    spec, dims[0], dims[1]
                )
                case.min_contrast = min_c
                checks["no_text_clipping"] = no_clip
                checks["text_contrast"] = contrast_ok
                checks["no_extra_dates"] = no_dates
            else:
                checks["no_text_clipping"] = False
                checks["text_contrast"] = False
                checks["no_extra_dates"] = False
        elif name == "compose":
            layers = (
                [layer for layer in spec.get("layers", []) if isinstance(layer, dict)]
                if spec
                else []
            )
            checks["elements"] = _photo_under_title(layers, *expected_dims)
            if spec and dims:
                no_clip, contrast_ok, min_c, no_dates = _check_layout_geometry(
                    spec, dims[0], dims[1]
                )
                case.min_contrast = min_c
                checks["no_text_clipping"] = no_clip
                checks["text_contrast"] = contrast_ok
                checks["no_extra_dates"] = no_dates
            else:
                checks["no_text_clipping"] = False
                checks["text_contrast"] = False
                checks["no_extra_dates"] = False

    return case


def run_graphics(
    profile: Profile,
    provider: Provider,
    *,
    cases: tuple[str, ...] = ("chart", "card", "compose"),
    save_dir: Path | None = None,
) -> GraphicsResult:
    result = GraphicsResult()
    for name in cases:
        case = _run_case(name, profile, provider, save_dir=save_dir)
        result.cases.append(case)
        result.duration_ms += case.duration_ms
    return result
