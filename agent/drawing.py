"""Bounded drawing vocabulary. Only Smith constructs SVG elements and attributes."""

import base64
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping

from .storage import has_secret
from .tools import InvalidArguments, RejectedArguments, unique_fields

MAX_SPEC = 24576
MAX_SIDE = 2048
INK = "#172C42"
PAPER = "#F7F9FC"
_COLOR = re.compile(r"#[0-9a-fA-F]{6}|none")
Layer = Mapping[str, object]


def _numeric(
    layer: Layer, key: str, lo: int = -4096, hi: int = 4096, default: float | None = None
) -> float:
    n = layer.get(key, default)
    if isinstance(n, bool) or not isinstance(n, (int, float)) or not lo <= n <= hi:
        raise InvalidArguments(f"{key} должно быть числом от {lo} до {hi}")
    return float(n)


def _color(layer: Layer, key: str, default: str) -> str:
    value = layer.get(key, default)
    if not isinstance(value, str) or not _COLOR.fullmatch(value):
        raise InvalidArguments(f"{key} требует цвет #RRGGBB или none")
    return value


def _keys(layer: Layer, allowed: str, name: str = "spec") -> None:
    unknown = layer.keys() - set(allowed.split())
    if unknown:
        fields = ", ".join(allowed.split())
        raise InvalidArguments(f"Неизвестные поля ({name}). Допустимы: {fields}")


def _check_strings(value: object) -> None:
    if isinstance(value, str):
        if has_secret(value):
            raise RejectedArguments
        if not value.isprintable():
            raise InvalidArguments("Подписи должны быть однострочными")
    elif isinstance(value, list):
        for item in value:
            _check_strings(item)
    elif isinstance(value, dict):
        for key, v in value.items():
            _check_strings(key)
            _check_strings(v)


def parse_spec(raw: str) -> dict[str, object]:
    if not raw or len(raw) > MAX_SPEC or len(raw.encode("utf-8", errors="replace")) > MAX_SPEC:
        raise InvalidArguments("Размер spec должен быть от 1 до 24 КиБ")
    try:
        value = json.loads(raw, object_pairs_hook=unique_fields)
        _check_strings(value)
    except (ValueError, RecursionError) as exc:
        raise InvalidArguments("Нужен корректный объект JSON в spec") from exc
    if not isinstance(value, dict):
        raise InvalidArguments("В spec нужен объект JSON")
    return value


def element(parent: ET.Element, tag: str, **fields: object) -> ET.Element:
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in fields.items()})


def canvas(width: int, height: int, background: str) -> ET.Element:
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height)
    )
    element(root, "rect", width=width, height=height, fill=background)
    return root


def label(
    root: ET.Element,
    text: str,
    x: float,
    y: float,
    size: float,
    color: str = INK,
    *,
    anchor: str = "start",
    weight: int = 400,
) -> None:
    element(
        root,
        "text",
        x=x,
        y=y,
        font_family="DejaVu Sans",
        font_weight=weight,
        font_size=size,
        fill=color,
        text_anchor=anchor,
    ).text = text


def _text_color(background: str) -> str:
    """Choose a legible default for plain cards. Photos need an explicit fill."""
    if background == "none":
        return INK

    def linear(channel: int) -> float:
        value = channel / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(channel) for channel in bytes.fromhex(background[1:]))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if luminance < 0.18:
        return "#FFFFFF"
    return INK if luminance >= 0.29 else "#000000"


def _shape(root: ET.Element, layer: Layer, text_color: str) -> None:
    kind = layer.get("type")
    fill = _color(layer, "fill", text_color if kind == "text" else INK)
    stroke = _color(layer, "stroke", "none")
    sw = _numeric(layer, "stroke_width", 0, 100, 2)
    if kind in ("polygon", "polyline"):
        _keys(layer, "type points fill stroke stroke_width", str(kind))
        points = layer.get("points")
        if not isinstance(points, list) or not 2 <= len(points) <= 200:
            raise InvalidArguments("points требует от 2 до 200 пар [x,y]")
        coords = []
        for point in points:
            if not isinstance(point, list) or len(point) != 2:
                raise InvalidArguments("Нужны пары [x,y]")
            x, y = (_numeric({"coordinate": v}, "coordinate") for v in point)
            coords.append(f"{x},{y}")
        element(
            root,
            str(kind),
            points=" ".join(coords),
            fill=fill if kind == "polygon" else "none",
            stroke=stroke if kind == "polygon" else _color(layer, "stroke", INK),
            stroke_width=sw,
            stroke_linejoin="round",
        )
        return
    if kind == "image":
        raise InvalidArguments("Слой image с местным файлом доступен только в image_compose")
    allowed_by_kind = {
        "rect": "type x y width height fill radius stroke stroke_width",
        "circle": "type x y radius fill stroke stroke_width",
        "line": "type x y x2 y2 stroke stroke_width",
        "text": "type x y text size weight anchor fill",
    }
    if not isinstance(kind, str) or kind not in allowed_by_kind:
        raise InvalidArguments("Нужен type rect, circle, line, polygon, polyline или text")
    _keys(layer, allowed_by_kind[kind], kind)
    x, y = _numeric(layer, "x"), _numeric(layer, "y")
    if kind == "rect":
        element(
            root,
            "rect",
            x=x,
            y=y,
            width=_numeric(layer, "width", 1),
            height=_numeric(layer, "height", 1),
            rx=_numeric(layer, "radius", 0, 2048, 0),
            fill=fill,
            stroke=stroke,
            stroke_width=sw,
        )
    elif kind == "circle":
        element(
            root,
            "circle",
            cx=x,
            cy=y,
            r=_numeric(layer, "radius", 1),
            fill=fill,
            stroke=stroke,
            stroke_width=sw,
        )
    elif kind == "line":
        element(
            root,
            "line",
            x1=x,
            y1=y,
            x2=_numeric(layer, "x2"),
            y2=_numeric(layer, "y2"),
            stroke=_color(layer, "stroke", INK),
            stroke_width=sw,
            stroke_linecap="round",
        )
    else:
        text = layer.get("text")
        anchor = layer.get("anchor", "start")
        weight = layer.get("weight", 400)
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 300:
            raise InvalidArguments("text требует строку длиной 1–300 символов")
        if anchor not in ("start", "middle", "end") or weight not in (400, 700):
            raise InvalidArguments("anchor=start|middle|end, weight=400|700")
        label(
            root,
            text,
            x,
            y,
            _numeric(layer, "size", 6, 300, 32),
            fill,
            anchor=str(anchor),
            weight=700 if weight == 700 else 400,
        )


def _image(root: ET.Element, layer: Layer, load: Callable[[str], bytes]) -> None:
    _keys(layer, "type path x y width height fit", "image")
    path = layer.get("path")
    fit = layer.get("fit", "contain")
    modes = {"contain": "xMidYMid meet", "cover": "xMidYMid slice", "stretch": "none"}
    if (
        not isinstance(path, str)
        or not path.strip()
        or not isinstance(fit, str)
        or fit not in modes
    ):
        raise InvalidArguments("Укажите путь path и fit=contain|cover|stretch")
    x, y = _numeric(layer, "x"), _numeric(layer, "y")
    width, height = _numeric(layer, "width", 1), _numeric(layer, "height", 1)
    data = base64.b64encode(load(path)).decode("ascii")
    node = element(
        root,
        "image",
        x=x,
        y=y,
        width=width,
        height=height,
        preserveAspectRatio=modes[fit],
        overflow="hidden",
    )
    node.set("{http://www.w3.org/1999/xlink}href", "data:image/png;base64," + data)


def draw(spec: Layer, load: Callable[[str], bytes] | None = None) -> ET.Element:
    _keys(spec, "width height background layers")
    w, h = spec.get("width", 1200), spec.get("height", 720)
    if (
        type(w) is not int
        or type(h) is not int
        or not (64 <= w <= MAX_SIDE and 64 <= h <= MAX_SIDE)
    ):
        raise InvalidArguments("width и height — целые от 64 до 2048")
    layers = spec.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 160:
        raise InvalidArguments("В layers нужен список из 1–160 слоёв")
    background = _color(spec, "background", PAPER)
    root = canvas(w, h, background)
    text_color = _text_color(background)
    count = 0
    for layer in layers:
        if not isinstance(layer, dict):
            raise InvalidArguments("Каждый слой должен быть объектом")
        if layer.get("type") == "image" and load:
            count += 1
            if count > 6:
                raise InvalidArguments("Максимум 6 растровых слоёв")
            _image(root, layer, load)
        else:
            _shape(root, layer, text_color)
    if load and not count:
        raise InvalidArguments("Для image_compose добавьте слой image с path")
    return root
