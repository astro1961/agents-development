"""Safe inline terminal image rendering (Kitty Unicode placeholders + chafa fallback)."""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.utils import get_cwidth

from .files import MAX_IMAGE_BYTES, Workspace
from .observability import LOG, safe
from .tools import InvalidArguments, RejectedArguments
from .ui import theme

_MAX_CHAFA_STDOUT = 512 * 1024
_KITTY_PLACEHOLDER = "\U0010eeee"
# Official Kitty Graphics Protocol row/column diacritics (indices 0..63).
_DIACRITICS: tuple[str, ...] = tuple(
    chr(code)
    for code in (
        0x0305,
        0x030D,
        0x030E,
        0x0310,
        0x0312,
        0x033D,
        0x033E,
        0x033F,
        0x0346,
        0x034A,
        0x034B,
        0x034C,
        0x0350,
        0x0351,
        0x0352,
        0x0357,
        0x035B,
        0x0363,
        0x0364,
        0x0365,
        0x0366,
        0x0367,
        0x0368,
        0x0369,
        0x036A,
        0x036B,
        0x036C,
        0x036D,
        0x036E,
        0x036F,
        0x0483,
        0x0484,
        0x0485,
        0x0486,
        0x0487,
        0x0592,
        0x0593,
        0x0594,
        0x0595,
        0x0597,
        0x0598,
        0x0599,
        0x059C,
        0x059D,
        0x059E,
        0x059F,
        0x05A0,
        0x05A1,
        0x05A8,
        0x05A9,
        0x05AB,
        0x05AC,
        0x05AF,
        0x05C4,
        0x0610,
        0x0611,
        0x0612,
        0x0613,
        0x0614,
        0x0615,
        0x0616,
        0x0617,
        0x0657,
        0x0658,
    )
)
_STYLE_CAPTION = "#6f8b99"
_STYLE_CARD = "#58cfc0"


@dataclass(frozen=True)
class ImageMeta:
    rel: str
    fmt: str
    width: int | None
    height: int | None
    size: int
    digest: str
    data: bytes


def _detect_image(data: bytes) -> tuple[str, int | None, int | None] | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if 0 < w * h <= 32_000_000 and max(w, h) <= 32768:
            return "png", w, h
        return None
    if data.startswith(b"\xff\xd8\xff") and len(data) >= 4:
        return "jpeg", None, None
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        w, h = struct.unpack("<HH", data[6:10])
        return ("gif", w, h) if 0 < w * h <= 32_000_000 else None
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", None, None
    return None


def load_workspace_image(workspace: Workspace, raw_path: str) -> ImageMeta | None:
    cleaned = raw_path.strip()
    if not cleaned or "://" in cleaned:
        return None
    try:
        rel, data = workspace.open_read_bytes(cleaned, max_bytes=MAX_IMAGE_BYTES)
    except (OSError, ValueError, InvalidArguments, RejectedArguments):
        return None
    detected = _detect_image(data)
    if detected is None:
        return None
    fmt, width, height = detected
    digest = hashlib.sha256(data).hexdigest()[:16]
    return ImageMeta(rel, fmt, width, height, len(data), digest, data)


def kitty_graphics_supported() -> bool:
    if theme.no_color():
        return False
    # Nested terminal wrappers/multiplexers often inherit TERM_PROGRAM or KITTY_WINDOW_ID
    # from the outer launcher without implementing Kitty Unicode placeholders.
    if any(os.environ.get(var) for var in ("HC_TERMINAL_ID", "HERDR_ENV", "TMUX", "STY")):
        return False
    term_prog = os.environ.get("TERM_PROGRAM", "").casefold()
    term = os.environ.get("TERM", "").casefold()
    if term == "dumb":
        return False
    if os.environ.get("KITTY_WINDOW_ID") or term in {"xterm-kitty", "xterm-ghostty"}:
        return True
    return term_prog in {"ghostty", "wezterm"}


def _grid_size(meta: ImageMeta, width: int) -> tuple[int, int]:
    max_cols = max(12, min(60, len(_DIACRITICS), width - 4))
    max_rows = min(20, len(_DIACRITICS))
    if meta.width and meta.height:
        # Terminal cells are roughly twice as tall as they are wide.
        ratio = (meta.height / meta.width) * 0.5
        cols = max_cols
        rows = round(cols * ratio)
        if rows > max_rows:
            rows = max_rows
            cols = max(8, min(max_cols, round(rows / max(ratio, 0.05))))
        rows = max(4, min(max_rows, rows))
        return cols, rows
    cols = min(max_cols, 48)
    return cols, max(6, min(max_rows, round(cols * 0.35)))


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _caption(alt: str, meta: ImageMeta) -> str:
    label = safe(alt).strip() or meta.rel
    dims = f"{meta.width}×{meta.height} · " if meta.width and meta.height else ""
    base = f"{label} · {meta.rel}" if label != meta.rel else meta.rel
    return f"🖼 {base} ({dims}{_format_size(meta.size)})"


def _kitty_upload_chunks(png_bytes: bytes, img_id: int, cols: int, rows: int) -> list[str]:
    encoded = base64.b64encode(png_bytes).decode("ascii")
    step = 4096
    chunks: list[str] = []
    for offset in range(0, len(encoded), step):
        part = encoded[offset : offset + step]
        more = 1 if offset + step < len(encoded) else 0
        if offset == 0:
            header = f"a=T,U=1,f=100,i={img_id},c={cols},r={rows},q=2,m={more}"
        else:
            header = f"m={more}"
        chunks.append(f"\x1b_G{header};{part}\x1b\\")
    return chunks


def _kitty_placeholder_rows(img_id: int, cols: int, rows: int) -> list[list[tuple[str, str]]]:
    style = f"#{img_id:06x}"
    out: list[list[tuple[str, str]]] = []
    for r in range(rows):
        row_d = _DIACRITICS[r]
        cells = "".join(f"{_KITTY_PLACEHOLDER}{row_d}{_DIACRITICS[c]}" for c in range(cols))
        # A trailing space overwrites the next screen cell so prompt_toolkit does not
        # emit an orphaned copy of the final combining diacritic after the row.
        out.append([("", "  "), (style, cells), ("", " ")])
    return out


def _render_chafa(data: bytes, cols: int, rows: int) -> list[list[tuple[str, str]]] | None:
    binary = shutil.which("chafa")
    if not binary:
        return None
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8"}
    try:
        proc = subprocess.run(
            [
                binary,
                "--format",
                "symbols",
                "--symbols",
                "half+space",
                "--colors",
                "full",
                "--size",
                f"{cols}x{rows}",
                "--animate",
                "off",
                "--probe",
                "off",
            ],
            input=data,
            capture_output=True,
            timeout=2.5,
            check=True,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not proc.stdout or len(proc.stdout) > _MAX_CHAFA_STDOUT:
        return None
    rendered = proc.stdout.decode("utf-8", errors="replace").rstrip("\r\n")
    if not rendered:
        return None
    lines: list[list[tuple[str, str]]] = []
    for raw_line in rendered.splitlines():
        spans = [(style, text) for style, text, *_ in to_formatted_text(ANSI(raw_line))]
        lines.append([("", "  "), *spans])
    return lines or None


@dataclass(frozen=True)
class Preview:
    path: str
    caption: str
    digest: str


class ImageRenderer:
    """Render validated Workspace images for Markdown and /view with caching."""

    def __init__(
        self,
        workspace: Workspace | None,
        *,
        write_raw: Callable[[str], None] | None = None,
        kitty: bool | None = None,
    ) -> None:
        self.workspace = workspace
        self._write_raw = write_raw
        self._kitty = (
            kitty
            if kitty is not None
            else (write_raw is not None and sys.stdout.isatty() and kitty_graphics_supported())
        )
        self._uploaded: dict[tuple[str, str, int, int], int] = {}
        self._prepared: dict[str, tuple[ImageMeta, list[list[tuple[str, str]]] | None, int]] = {}
        self.revision = 0
        self._next_id = secrets.randbelow(0xFFFFFE) + 1

    def prepare(self, alt: str, path: str, width: int) -> Preview | None:
        """Worker-only I/O. Publish a bounded snapshot for the renderer."""
        if not self.workspace:
            return None
        meta = load_workspace_image(self.workspace, path)
        if not meta:
            return None
        cached = self._prepared.get(meta.digest)
        needs_rerender = (
            cached is not None
            and cached[1] is not None
            and not (self._kitty and meta.fmt == "png")
            and cached[2] > width
        )
        if cached is None or needs_rerender:
            rows = None
            symbol_width = 0
            if not theme.no_color() and not (self._kitty and meta.fmt == "png"):
                rows = _render_chafa(meta.data, *_grid_size(meta, width))
                if rows:
                    symbol_width = max(sum(get_cwidth(t) for _, t in row) for row in rows)
                    LOG.info("image_rendered", extra={"rows": len(rows)})
            if cached is None and len(self._prepared) >= 6:
                self._prepared.pop(next(iter(self._prepared)))
                self.revision += 1
            elif needs_rerender:
                self.revision += 1
            self._prepared[meta.digest] = (meta, rows, symbol_width)
        return Preview(path, _caption(alt, meta), meta.digest)

    def render(self, alt: str, raw_path: str, width: int) -> list[list[tuple[str, str]]] | None:
        preview = self.prepare(alt, raw_path, width)
        return self.display(preview, width) if preview else None

    def display(self, preview: Preview, width: int) -> list[list[tuple[str, str]]]:
        card = [[(_STYLE_CARD, f"  {preview.caption}")]]
        cached = self._prepared.get(preview.digest)
        if not cached or width < 16:
            return card
        meta, symbols, symbol_width = cached
        cols, rows = _grid_size(meta, width)
        caption = [(_STYLE_CAPTION, f"  {preview.caption}")]
        if self._kitty and self._write_raw and meta.fmt == "png":
            key = (meta.rel, meta.digest, cols, rows)
            img_id = self._uploaded.get(key)
            if img_id is None:
                img_id = self._next_id
                self._next_id = img_id % 0xFFFFFE + 1
                try:
                    for old in tuple(self._uploaded):
                        if old[1] == meta.digest or old[1] not in self._prepared:
                            self._delete(self._uploaded.pop(old))
                    for seq in _kitty_upload_chunks(meta.data, img_id, cols, rows):
                        self._write_raw(seq)
                except OSError:
                    LOG.warning("kitty_image_upload_failed")
                    return card
                self._uploaded[key] = img_id
                LOG.info("image_rendered", extra={"rows": rows})
            return [*_kitty_placeholder_rows(img_id, cols, rows), caption]
        if symbols and symbol_width <= width:
            return [*symbols, caption]
        return card

    def _delete(self, img_id: int) -> None:
        if self._write_raw:
            try:
                self._write_raw(f"\x1b_Ga=d,d=I,i={img_id},q=2\x1b\\")
            except OSError:
                pass

    def reset_terminal(self) -> None:
        for img_id in self._uploaded.values():
            self._delete(img_id)
        self._uploaded.clear()

    def clear_cache(self) -> None:
        self._prepared.clear()
        self.revision += 1

    def reset(self) -> None:
        self.clear_cache()
        self.reset_terminal()
