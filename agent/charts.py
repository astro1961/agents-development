"""Terminal Cartesian Braille line charts and horizontal bar charts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from prompt_toolkit.utils import get_cwidth

from .observability import safe

_BRAILLE_BASE = 0x2800
# Bit map for dot (dx in 0..1, dy in 0..3) inside a 2x4 Unicode Braille cell.
_DOT_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)
_SERIES_STYLES = (
    "#58cfc0",  # teal
    "#e0af68",  # amber
    "#f7768e",  # coral
    "#9ece6a",  # green
    "#7aa2f7",  # blue
)
_STYLE_AXIS = "#5c7a89"
_STYLE_TITLE = "bold #58cfc0"
_STYLE_LABEL = "#7c8b9c"
_MAX_CHART_BYTES = 16_384
_MAX_SERIES = 5
_MAX_POINTS = 60


@dataclass(frozen=True)
class _Series:
    name: str
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class ChartSpec:
    kind: str
    title: str
    unit: str
    labels: tuple[str, ...]
    series: tuple[_Series, ...]
    y_min: float | None
    y_max: float | None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    # Beyond the exact integer range the ±1 padding of a flat axis can vanish.
    if abs(value) >= 2**53:
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def parse_chart(raw: str) -> ChartSpec | None:
    if not raw or len(raw.encode("utf-8")) > _MAX_CHART_BYTES:
        return None
    try:
        data: Any = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    kind = str(data.get("type", "line")).strip().casefold()
    if kind not in {"line", "bar"}:
        return None
    title = safe(str(data.get("title", ""))).strip()[:80]
    unit = safe(str(data.get("unit", ""))).strip()[:12]
    raw_x = data.get("x")
    if not isinstance(raw_x, list) or not raw_x or len(raw_x) > _MAX_POINTS:
        return None
    labels = tuple(safe(str(item)).strip()[:24] for item in raw_x)
    raw_series = data.get("series")
    if not isinstance(raw_series, list) or not raw_series or len(raw_series) > _MAX_SERIES:
        return None
    series: list[_Series] = []
    for entry in raw_series:
        if not isinstance(entry, dict):
            return None
        name = safe(str(entry.get("name", ""))).strip()[:32]
        vals = entry.get("values")
        if not name or not isinstance(vals, list) or len(vals) != len(labels):
            return None
        parsed_vals: list[float | None] = []
        for item in vals:
            if item is None:
                parsed_vals.append(None)
                continue
            num = _finite_number(item)
            if num is None:
                return None
            parsed_vals.append(num)
        if not any(v is not None for v in parsed_vals):
            return None
        series.append(_Series(name, tuple(parsed_vals)))
    y_min = _finite_number(data.get("y_min")) if "y_min" in data else None
    y_max = _finite_number(data.get("y_max")) if "y_max" in data else None
    if ("y_min" in data and y_min is None) or ("y_max" in data and y_max is None):
        return None
    values = [v for s in series for v in s.values if v is not None]
    if (y_min is not None and y_min > min(values)) or (y_max is not None and y_max < max(values)):
        return None
    if y_min is not None and y_min == y_max:
        return None
    if kind == "bar" and (len(series) != 1 or min(values) < 0 or y_min not in (None, 0)):
        return None
    return ChartSpec(kind, title, unit, labels, tuple(series), y_min, y_max)


def format_number(val: float, unit: str = "") -> str:
    if 0 < abs(val) < 0.01:
        text = f"{val:.3g}"
    elif val.is_integer():
        text = f"{int(round(val))}"
    elif abs(val) >= 10:
        text = f"{val:.1f}"
    else:
        text = f"{val:.2f}".rstrip("0").rstrip(".")
    if not unit:
        return text
    sep = " " if unit[0].isalnum() else ""
    return f"{text}{sep}{unit}"


def _draw_segment(
    dots: list[list[int]],
    owners: list[list[int]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    series_idx: int,
    height_px: int,
    width_px: int,
) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        if 0 <= x0 < width_px and 0 <= y0 < height_px:
            cx, cy = x0 // 2, y0 // 4
            dots[cy][cx] |= _DOT_BITS[y0 % 4][x0 % 2]
            if owners[cy][cx] < 0 or series_idx < owners[cy][cx]:
                owners[cy][cx] = series_idx
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _clip_cells(text: str, max_cells: int) -> str:
    if max_cells <= 0:
        return ""
    out: list[str] = []
    used = 0
    for ch in text:
        cw = max(0, get_cwidth(ch))
        if used + cw > max_cells:
            break
        out.append(ch)
        used += cw
    return "".join(out)


def _pad_left(text: str, width: int) -> str:
    return " " * max(0, width - get_cwidth(text)) + text


def _pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - get_cwidth(text))


def _place_label(canvas: list[str | None], start: int, label: str, plot_cols: int) -> int:
    pos = start
    last_idx: int | None = None
    for ch in label:
        cw = max(0, get_cwidth(ch))
        if cw == 0:
            if last_idx is not None and canvas[last_idx] is not None:
                canvas[last_idx] = (canvas[last_idx] or "") + ch
            continue
        if pos + cw > plot_cols:
            break
        canvas[pos] = ch
        for k in range(1, cw):
            canvas[pos + k] = None
        last_idx = pos
        pos += cw
    return pos


def _render_x_axis(labels: tuple[str, ...], plot_cols: int, pad_left: int) -> str:
    n = len(labels)
    canvas: list[str | None] = [" "] * max(plot_cols, 1)
    if n == 1:
        shown = _clip_cells(labels[0], plot_cols)
        w = get_cwidth(shown)
        pos = plot_cols // 2
        start = max(0, min(plot_cols - w, pos - w // 2))
        _place_label(canvas, start, shown, plot_cols)
        return " " * pad_left + "".join(c for c in canvas if c is not None).rstrip()
    step = (plot_cols - 1) / (n - 1)
    used_until = -1
    for idx, label in enumerate(labels):
        shown = _clip_cells(label, plot_cols)
        w = get_cwidth(shown)
        col = round(idx * step)
        start = max(0, min(plot_cols - w, col - w // 2))
        if idx == n - 1:
            start = max(0, plot_cols - w)
        if start <= used_until:
            continue
        used_until = _place_label(canvas, start, shown, plot_cols)
    return " " * pad_left + "".join(c for c in canvas if c is not None).rstrip()


def _render_line(spec: ChartSpec, width: int) -> list[list[tuple[str, str]]]:
    all_vals = [v for s in spec.series for v in s.values if v is not None]
    lo = spec.y_min if spec.y_min is not None else min(all_vals)
    hi = spec.y_max if spec.y_max is not None else max(all_vals)
    if spec.y_min is None and lo > 0 and spec.unit == "%":
        lo = 0.0
    if lo == hi:
        lo -= 1.0
        hi += 1.0
    tick_hi = format_number(hi, spec.unit)
    tick_mid = format_number((lo + hi) / 2, spec.unit)
    tick_lo = format_number(lo, spec.unit)
    label_w = max(get_cwidth(tick_hi), get_cwidth(tick_mid), get_cwidth(tick_lo), 4)
    plot_cols = max(16, min(68, width - label_w - 4))
    plot_rows = max(6, min(14, round(plot_cols * 0.24)))
    width_px = plot_cols * 2
    height_px = plot_rows * 4

    dots = [[0 for _ in range(plot_cols)] for _ in range(plot_rows)]
    owners = [[-1 for _ in range(plot_cols)] for _ in range(plot_rows)]
    n = len(spec.labels)

    def to_px(idx: int, val: float) -> tuple[int, int]:
        x = round(idx * (width_px - 1) / (n - 1)) if n > 1 else width_px // 2
        frac = max(0.0, min(1.0, (val - lo) / (hi - lo)))
        y = round((1.0 - frac) * (height_px - 1))
        return x, y

    for s_idx, s in enumerate(spec.series):
        prev: tuple[int, int] | None = None
        for idx, val in enumerate(s.values):
            if val is None:
                prev = None
                continue
            cur = to_px(idx, val)
            if prev is None:
                _draw_segment(
                    dots, owners, cur[0], cur[1], cur[0], cur[1], s_idx, height_px, width_px
                )
            else:
                _draw_segment(
                    dots, owners, prev[0], prev[1], cur[0], cur[1], s_idx, height_px, width_px
                )
            prev = cur

    lines: list[list[tuple[str, str]]] = []
    if spec.title:
        lines.append([(_STYLE_TITLE, f"  {spec.title}")])

    mid_row = (plot_rows - 1) // 2
    for row in range(plot_rows):
        if row == 0:
            y_label = tick_hi
            axis_char = "┤ "
        elif row == mid_row:
            y_label = tick_mid
            axis_char = "┤ "
        elif row == plot_rows - 1:
            y_label = tick_lo
            axis_char = "┤ "
        else:
            y_label = ""
            axis_char = "│ "
        spans: list[tuple[str, str]] = [
            (_STYLE_LABEL, f"  {_pad_left(y_label, label_w)} "),
            (_STYLE_AXIS, axis_char),
        ]
        # Group consecutive cells with the same style to keep FormattedText compact.
        run_style = ""
        run_text: list[str] = []
        for col in range(plot_cols):
            bits = dots[row][col]
            ch = chr(_BRAILLE_BASE + bits)
            st = _SERIES_STYLES[owners[row][col] % len(_SERIES_STYLES)] if bits else ""
            if st == run_style:
                run_text.append(ch)
            else:
                if run_text:
                    spans.append((run_style, "".join(run_text)))
                run_style = st
                run_text = [ch]
        if run_text:
            spans.append((run_style, "".join(run_text)))
        lines.append(spans)

    # X axis baseline with tick marks at plotted label positions.
    axis = ["─"] * plot_cols
    if n > 1:
        for idx in range(n):
            col = round(idx * (plot_cols - 1) / (n - 1))
            if 0 <= col < plot_cols:
                axis[col] = "┬"
    lines.append(
        [
            ("", " " * (label_w + 3)),
            (_STYLE_AXIS, "└─" + "".join(axis)),
        ]
    )
    lines.append([(_STYLE_LABEL, _render_x_axis(spec.labels, plot_cols, label_w + 5))])

    # Compact legend with start → end values, wrapped cleanly between series entries.
    legend_row: list[tuple[str, str]] = [("", "  ")]
    legend_w = 2
    legend_count = 0
    for s_idx, s in enumerate(spec.series):
        valid = [v for v in s.values if v is not None]
        summary = (
            f"{format_number(valid[0], spec.unit)} → {format_number(valid[-1], spec.unit)}"
            if len(valid) >= 2
            else format_number(valid[0], spec.unit)
        )
        color = _SERIES_STYLES[s_idx % len(_SERIES_STYLES)]
        item_spans = [
            (f"bold {color}", "━ "),
            ("", f"{s.name} "),
            (_STYLE_LABEL, f"({summary})"),
        ]
        item_w = sum(get_cwidth(text) for _, text in item_spans)
        if legend_count > 0 and legend_w + 3 + item_w > width:
            lines.append(legend_row)
            legend_row = [("", "  ")]
            legend_w = 2
            legend_count = 0
        elif legend_count > 0:
            legend_row.append(("", "   "))
            legend_w += 3
        legend_row.extend(item_spans)
        legend_w += item_w
        legend_count += 1
    if legend_count > 0:
        lines.append(legend_row)
    return lines


def _render_bar(spec: ChartSpec, width: int) -> list[list[tuple[str, str]]]:
    s = spec.series[0]
    valid = [v for v in s.values if v is not None]
    hi = spec.y_max or max(valid) or 1.0
    label_w = min(24, max(get_cwidth(x) for x in spec.labels))
    val_strs = [format_number(v, spec.unit) if v is not None else "—" for v in s.values]
    val_w = max(get_cwidth(v) for v in val_strs)
    bar_w = max(10, min(48, width - label_w - val_w - 8))
    lines: list[list[tuple[str, str]]] = []
    if spec.title:
        lines.append([(_STYLE_TITLE, f"  {spec.title}")])
    color = _SERIES_STYLES[0]
    for label, val, val_str in zip(spec.labels, s.values, val_strs, strict=True):
        shown_label = _pad_right(_clip_cells(label, label_w), label_w)
        fill = 0 if val is None else max(0, min(bar_w, round((max(0.0, val) / hi) * bar_w)))
        lines.append(
            [
                ("", f"  {shown_label} "),
                (_STYLE_AXIS, "│ "),
                (color, "█" * fill),
                (_STYLE_LABEL, "░" * (bar_w - fill) + f"  {_pad_left(val_str, val_w)}"),
            ]
        )
    return lines


def render_chart(raw: str, width: int) -> list[list[tuple[str, str]]] | None:
    """Return styled chart lines for a ```chart JSON block, or None if invalid."""
    spec = parse_chart(raw)
    if spec is None:
        return None
    safe_width = max(32, width)
    return _render_line(spec, safe_width) if spec.kind == "line" else _render_bar(spec, safe_width)
