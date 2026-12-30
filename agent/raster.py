"""Decode bounded raster bytes with a fixed coder and remove ancillary metadata."""

import shutil
import struct
import subprocess

from .files import MAX_IMAGE_BYTES
from .tools import InvalidArguments

PNG = b"\x89PNG\r\n\x1a\n"


def normalize_png(data: bytes, timeout: float) -> bytes:
    if len(data) > MAX_IMAGE_BYTES:
        raise InvalidArguments("Входное изображение больше 5 МиБ")
    if data.startswith(PNG):
        coder = "png"
    elif data.startswith(b"\xff\xd8\xff"):
        coder = "jpeg"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        coder = "webp"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        coder = "gif"
    else:
        raise InvalidArguments("Нужен файл PNG, JPEG, GIF или WebP")
    binary = shutil.which("magick", path="/usr/local/bin:/usr/bin:/bin")
    if not binary:
        raise InvalidArguments("Для обработки растра требуется ImageMagick 7 (magick)")
    if timeout <= 0:
        raise TimeoutError
    # Do not expose user paths, response URLs or the agent environment to the decoder.
    command = [
        binary,
        "-limit",
        "thread",
        "1",
        "-limit",
        "memory",
        "256MiB",
        "-limit",
        "map",
        "0",
        "-limit",
        "disk",
        "0",
        "-limit",
        "width",
        "8192",
        "-limit",
        "height",
        "8192",
        "-limit",
        "list-length",
        "32",
        "-regard-warnings",
        coder + ":-[0]",
        "-auto-orient",
        "-resize",
        "2048x2048>",
        "-strip",
        "-depth",
        "8",
        "PNG32:-",
    ]
    proc: subprocess.CompletedProcess[bytes] = subprocess.run(
        command,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=min(timeout, 10),
        cwd="/",
        env={"LC_ALL": "C.UTF-8"},
    )
    image = proc.stdout
    if (
        proc.returncode
        or not image.startswith(PNG)
        or not 24 < len(image) <= MAX_IMAGE_BYTES
        or max(struct.unpack(">II", image[16:24])) > 2048
    ):
        raise InvalidArguments("Не удалось декодировать изображение в пределах лимита PNG")
    return image
