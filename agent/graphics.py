"""Graphics tools with an explicit workspace and exclusive PNG publication."""

import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import partial

from .chart_image import chart_svg
from .config import load_registry
from .drawing import draw, parse_spec
from .files import MAX_IMAGE_BYTES, Workspace
from .image_generation import GenerationError, generate, validate_prompt
from .observability import LOG
from .raster import normalize_png
from .storage import has_secret
from .tools import (
    ActionError,
    Arguments,
    InvalidArguments,
    Parameter,
    RejectedArguments,
    Tool,
    ToolSpec,
    text_arg,
)


@dataclass(frozen=True)
class LayoutParameter(Parameter):
    """Expose structured fields over the wire without double-escaping the drawing."""

    tool: str = ""

    def schema(self) -> dict[str, object]:
        number = {"type": "number"}
        string = {"type": "string"}
        if self.tool == "chart_image":
            point = {"anyOf": [number, {"type": "null"}]}
            series = {"name": string, "values": {"type": "array", "items": point}}
            fields = {
                "type": {"type": "string", "enum": ["line", "bar"]},
                "title": string,
                "unit": string,
                "y_min": number,
                "y_max": number,
                "x": {"type": "array", "items": string},
                "series": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": series,
                        "required": ["name", "values"],
                    },
                },
            }
            required = ["x", "series"]
        else:
            shapes = ["text", "rect", "circle", "line", "polygon", "polyline"]
            layer: dict[str, object] = {
                **dict.fromkeys(
                    "x y x2 y2 width height radius stroke_width size weight".split(), number
                ),
                **dict.fromkeys("fill stroke text".split(), string),
                "anchor": {"type": "string", "enum": ["start", "middle", "end"]},
                "type": {"type": "string", "enum": shapes},
                "points": {"type": "array", "items": {"type": "array", "items": number}},
            }
            if self.tool == "image_compose":
                shapes.append("image")
                layer.update(
                    path=string, fit={"type": "string", "enum": ["contain", "cover", "stretch"]}
                )
            fields = {
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "background": string,
                "layers": {
                    "type": "array",
                    "items": {"type": "object", "properties": layer, "required": ["type"]},
                },
            }
            required = ["width", "height", "layers"]
        return {"type": "object", "properties": fields, "required": required}


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def has_magick() -> bool:
    return bool(shutil.which("magick", path="/usr/local/bin:/usr/bin:/bin"))


def render_png(root: ET.Element, deadline: float) -> bytes:
    binary = shutil.which("rsvg-convert", path="/usr/local/bin:/usr/bin:/bin")
    if not binary:
        raise InvalidArguments("Для создания PNG нужна утилита rsvg-convert")
    proc: subprocess.CompletedProcess[bytes] = subprocess.run(
        [binary, "--format=png"],
        input=ET.tostring(root, encoding="utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        cwd="/",
        env={"LC_ALL": "C.UTF-8"},
        timeout=min(10, remaining(deadline)),
    )
    if len(proc.stdout) > MAX_IMAGE_BYTES:
        raise InvalidArguments("PNG больше 5 МиБ. Уменьшите размер холста")
    return proc.stdout


def validate_request(name: str, args: Arguments) -> None:
    path = text_arg(args, "path").strip()
    if has_secret(path) or not path.isprintable() or any(c in path for c in "<>"):
        raise RejectedArguments
    if not path.casefold().endswith(".png"):
        raise InvalidArguments("Укажите новый файл с расширением .png")
    if name == "image_generate":
        validate_prompt(args)
    else:
        parse_spec(text_arg(args, "spec"))


class Graphics:
    def __init__(
        self,
        workspace: Workspace,
        *,
        image_model: str | None = None,
        image_enabled: bool | None = None,
    ) -> None:
        self.workspace = workspace
        if image_enabled is None:
            self.image_enabled = True
            self.image_model: str | None = image_model or load_registry().defaults.image_model
        else:
            self.image_enabled = image_enabled
            self.image_model = image_model if image_enabled else None

    def compose(self, spec: dict[str, object], deadline: float) -> ET.Element:
        total = 0

        def load(path: str) -> bytes:
            nonlocal total
            _, data = self.workspace.open_read_bytes(path, max_bytes=MAX_IMAGE_BYTES)
            png = normalize_png(data, remaining(deadline))
            total += len(png)
            if total > 12 * 1024 * 1024:
                raise InvalidArguments("Растровые слои превышают 12 МиБ")
            return png

        return draw(spec, load)

    def create(self, name: str, args: Arguments, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        validate_request(name, args)
        parts = self.workspace.normalize_path(text_arg(args, "path"))
        if error := self.workspace.duplicate_root_error(parts):
            return ActionError(error)
        start = time.monotonic()
        status = "failed"
        LOG.info("graphics_started")
        try:
            self.workspace.check_new_file(parts)
            if name == "image_generate":
                if not shutil.which("magick", path="/usr/local/bin:/usr/bin:/bin"):
                    raise InvalidArguments("Сначала установите ImageMagick 7")
                data = normalize_png(generate(args, deadline), remaining(deadline))
            else:
                raw = text_arg(args, "spec")
                if name == "chart_image":
                    root = chart_svg(raw)
                elif name == "image_compose":
                    root = self.compose(parse_spec(raw), deadline)
                else:
                    root = draw(parse_spec(raw))
                data = render_png(root, deadline)
            remaining(deadline)
            rel = self.workspace.create_png(parts, data)
            status = "ok"
            return f"Создан PNG {rel} ({len(data)} байт). Вывод в чат автоматический."
        except GenerationError as exc:
            return ActionError(str(exc))
        except FileNotFoundError:
            return ActionError("Не найден исходный файл. Проверьте путь в рабочей папке.")
        except ValueError as exc:
            if isinstance(exc, InvalidArguments):
                raise
            return ActionError("Превышен предел размера исходного файла.")
        except FileExistsError:
            return ActionError("Файл уже существует. Выберите новое имя PNG.")
        except (TimeoutError, subprocess.TimeoutExpired):
            status = "timeout"
            return ActionError("Время создания изображения истекло.")
        except (OSError, subprocess.SubprocessError):
            return ActionError("Не удалось создать PNG. Проверьте файлы и доступ к папке.")
        finally:
            LOG.info(
                "graphics_finished",
                extra={"status": status, "duration_ms": int((time.monotonic() - start) * 1000)},
            )

    def tools(self) -> tuple[Tool, ...]:
        descriptions = {
            "image_compose": "Собрать PNG из местного фото и подписей. spec пример: "
            '{"width":800,"height":600,"layers":[{"type":"image","path":"a.png","x":0,'
            '"y":0,"width":800,"height":600,"fit":"cover"},{"type":"rect","x":24,"y":28,'
            '"width":220,"height":72,"radius":12,"fill":"#102B39"},{"type":"text","text":"Итог",'
            '"x":44,"y":78,"size":40,"fill":"#FFFFFF"}]}. Под текст поверх фото ставь '
            "контрастную подложку rect. y текста задаёт базовую линию.",
            "chart_image": 'График PNG, spec — JSON {"type":"line","title":"Рост","x":["А","Б"],'
            '"series":[{"name":"Ряд","values":[2,5]}]}. Для bar один ряд. '
            "Сохраняй язык и подписи запроса.",
            "image_render": 'Нарисовать PNG. spec — объект {"width":900,"height":600,'
            '"background":"#FFFFFF","layers":[{"type":"text","x":40,"y":80,"text":"Итог"}]}. '
            "Слои rect, circle (x,y,radius), line, polygon, polyline, "
            "text (size, weight 400/700, fill #RRGGBB).",
        }
        local = tuple(
            Tool(
                ToolSpec(
                    name,
                    description,
                    {
                        "path": Parameter(description="Новый .png в рабочей папке"),
                        "spec": LayoutParameter(tool=name),
                    },
                    mutating=True,
                    reads_private=name == "image_compose",
                    domain="files",
                ),
                partial(self.create, name),
            )
            for name, description in descriptions.items()
        )
        if not self.image_enabled or not has_magick():
            return local
        registry = load_registry()
        active_key = self.image_model or registry.defaults.image_model
        active_cfg = registry.image_models.get(active_key)
        ratios = active_cfg.aspect_ratios if active_cfg is not None else ("1:1",)
        cloud = Tool(
            ToolSpec(
                "image_generate",
                "Создать PNG по описанию во внешнем сервисе. Только по запросу пользователя.",
                {
                    "path": Parameter(description="Новый .png"),
                    "prompt": Parameter(description="Публичное описание"),
                    "aspect_ratio": Parameter(
                        "enum",
                        f"Соотношение сторон: {', '.join(ratios)}",
                        required=False,
                        choices=ratios,
                    ),
                },
                mutating=True,
                sends_external=True,
                domain="files",
            ),
            partial(self.create, "image_generate"),
        )
        return (cloud,) + local
