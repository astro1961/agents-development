"""PNG chart layout using the same numeric contract as terminal charts."""

import math
import xml.etree.ElementTree as ET

from prompt_toolkit.utils import get_cwidth

from .charts import ChartSpec, format_number, parse_chart
from .drawing import canvas, element, label
from .tools import InvalidArguments

_COLORS = ("#087F78", "#C0552A", "#5068BF", "#A34272", "#72611C")
_MUTED = "#52697D"


def _clip(text: str, cells: int) -> str:
    if get_cwidth(text) <= cells:
        return text
    while text and get_cwidth(text) > cells - 1:
        text = text[:-1]
    return text + "…"


def _legend(root: ET.Element, spec: ChartSpec) -> None:
    col_width = 1160 // len(spec.series)
    for i, series in enumerate(spec.series):
        x = 60 + i * col_width
        element(root, "circle", cx=x + 7, cy=111, r=7, fill=_COLORS[i])
        label(root, _clip(series.name, (col_width - 27) // 13), x + 24, 118, 19, _MUTED)


def chart_svg(raw: str) -> ET.Element:
    spec = parse_chart(raw)
    if spec is None:
        raise InvalidArguments(
            "Проверьте x, series, значения и диапазон. Для bar нужен один неотрицательный ряд."
        )
    n = len(spec.labels)
    if spec.kind == "bar" and n > 30:
        raise InvalidArguments("Для bar допустимо до 30 категорий")
    height = max(540, 212 + 60 * n) if spec.kind == "bar" else 720
    root = canvas(1280, height, "#FFFFFF")
    element(root, "rect", x=56, y=30, width=6, height=42, rx=3, fill=_COLORS[0])
    title = spec.title or ("Динамика" if spec.kind == "line" else "Сравнение")
    label(root, _clip(title, 50), 82, 64, 34, weight=700)
    _legend(root, spec)
    values = [v for s in spec.series for v in s.values if v is not None]
    hi = spec.y_max if spec.y_max is not None else max(values)
    if spec.kind == "bar":
        for i, (name, value) in enumerate(zip(spec.labels, spec.series[0].values, strict=True)):
            y = 155 + (height - 198) * (i + 0.5) / n
            label(root, _clip(name, 20), 305, y + 7, 20, anchor="end")
            element(root, "rect", x=334, y=y - 15, width=560, height=30, rx=6, fill="#EFF4F8")
            if value is not None:
                element(
                    root,
                    "rect",
                    x=334,
                    y=y - 15,
                    width=560 * (value / (hi or 1.0)),
                    height=30,
                    rx=6,
                    fill=_COLORS[0],
                )
            label(
                root,
                format_number(value, spec.unit) if value is not None else "—",
                920,
                y + 7,
                18,
                weight=700,
            )
        return root

    lo = spec.y_min if spec.y_min is not None else min(values)
    if spec.y_min is None and spec.unit == "%" and lo > 0:
        lo = 0
    if hi == lo:
        hi += 1
        lo -= 1
    left, right, top, bottom = 226, 1195, 176, 611
    if spec.unit:
        label(root, spec.unit, left - 22, 141, 17, _MUTED, anchor="end")
    for tick in range(6):
        y = top + (bottom - top) * tick / 5
        v = hi - (hi - lo) * tick / 5
        element(root, "line", x1=left, x2=right, y1=y, y2=y, stroke="#DFE7EF", stroke_width=2)
        label(root, format_number(float(v)), left - 22, y + 6, 17, _MUTED, anchor="end")
    step = (right - left) / max(1, n - 1)
    xs = [left + step * i if n > 1 else (left + right) / 2 for i in range(n)]
    stride = max(1, math.ceil(130 / step))
    for i, (x, text) in enumerate(zip(xs, spec.labels, strict=True)):
        if i == n - 1 or (i % stride == 0 and n - 1 - i >= stride):
            label(root, _clip(text, 10), x, bottom + 46, 18, _MUTED, anchor="middle")
    for j, series in enumerate(spec.series):
        previous = None
        for x, value in zip(xs, series.values, strict=True):
            if value is None:
                previous = None
                continue
            y = bottom - (value - lo) / (hi - lo) * (bottom - top)
            if previous is not None:
                element(
                    root,
                    "line",
                    x1=previous[0],
                    y1=previous[1],
                    x2=x,
                    y2=y,
                    stroke=_COLORS[j],
                    stroke_width=4,
                    stroke_linecap="round",
                )
            element(
                root, "circle", cx=x, cy=y, r=6, fill=_COLORS[j], stroke="#FFFFFF", stroke_width=2
            )
            previous = (x, y)
    return root
