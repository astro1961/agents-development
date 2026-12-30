"""Tests for inline terminal image rendering (Kitty Unicode placeholders, chafa, fallback)."""

import os
import shutil
import struct
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.files import Workspace
from agent.images import ImageRenderer, load_workspace_image
from agent.markdown import render_markdown


def _make_png(w: int = 16, h: int = 12) -> bytes:
    raw = b"".join(b"\x00" + bytes([88, 207, 192] * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class ImageTests(unittest.TestCase):
    def setUp(self) -> None:
        base = Path(self.enterContext(TemporaryDirectory()))
        self.root = base / "work"
        self.root.mkdir()
        self.ws = Workspace(self.root)
        self.png = _make_png(32, 16)
        (self.root / "chart.png").write_bytes(self.png)

    def test_security_boundaries_and_validation(self) -> None:
        meta = load_workspace_image(self.ws, "chart.png")
        assert meta is not None
        self.assertEqual(
            (meta.rel, meta.fmt, meta.width, meta.height), ("chart.png", "png", 32, 16)
        )

        # Remote URLs, path traversal, symlinks, and non-image files are rejected cleanly.
        (self.root / "fake.png").write_text("not an image", encoding="utf-8")
        outside = self.root.parent / "secret.png"
        outside.write_bytes(self.png)
        (self.root / "link.png").symlink_to(outside)
        for bad in ("https://example.com/a.png", "../secret.png", "link.png", "fake.png", ""):
            self.assertIsNone(load_workspace_image(self.ws, bad))

    def test_kitty_unicode_placeholders_upload_cache_and_reset(self) -> None:
        sent: list[str] = []
        renderer = ImageRenderer(self.ws, write_raw=sent.append, kitty=True)
        ft = render_markdown(
            "Вот график:\n\n![Динамика](chart.png)\n", width=60, image_renderer=renderer.render
        )
        plain = "".join(text for _, text, *_ in ft)
        self.assertIn("\U0010eeee", plain)
        self.assertIn("🖼 Динамика · chart.png (32×16", plain)
        self.assertEqual(len(sent), 1)
        self.assertIn("\x1b_Ga=T,U=1,f=100,i=", sent[0])
        self.assertIn(",q=2,", sent[0])

        # Second render at the same width reuses cached upload without resending bytes.
        render_markdown("![Динамика](chart.png)", width=60, image_renderer=renderer.render)
        self.assertEqual(len(sent), 1)

        # Reset frees terminal image placements cleanly.
        renderer.reset()
        owned = sent[0].split(",i=")[1].split(",")[0]
        self.assertIn(f"a=d,d=I,i={owned},q=2", sent[-1])
        self.assertFalse(any("d=A" in seq for seq in sent))

    def test_bounded_images_resize_and_extreme_dimensions(self) -> None:
        sent: list[str] = []
        renderer = ImageRenderer(self.ws, write_raw=sent.append, kitty=True)
        first = renderer.prepare("", "chart.png", 80)
        assert first
        renderer.display(first, 80)
        renderer.display(first, 36)
        self.assertEqual(len(renderer._uploaded), 1)
        self.assertIn("d=I", sent[1])
        for w in range(33, 40):
            (self.root / "chart.png").write_bytes(_make_png(w, 16))
            renderer.prepare("", "chart.png", 50)
        self.assertEqual(len(renderer._prepared), 6)
        self.assertEqual(len(renderer.display(first, 80)), 1)
        (self.root / "chart.png").write_bytes(
            self.png[:16] + struct.pack(">II", 100000, 100000) + self.png[24:]
        )
        self.assertIsNone(renderer.prepare("", "chart.png", 40))

    def test_no_color_card_and_chafa_fallback(self) -> None:
        with patch.dict(os.environ, {"NO_COLOR": "1"}):
            card_renderer = ImageRenderer(self.ws, kitty=False)
            ft = render_markdown(
                "![Схема](chart.png)", width=60, image_renderer=card_renderer.render
            )
            text = "".join(v for _, v, *_ in ft)
            self.assertIn("🖼 Схема · chart.png (32×16", text)
            self.assertNotIn("\U0010eeee", text)

        if shutil.which("chafa"):
            with patch.dict(os.environ, {"NO_COLOR": ""}):
                chafa_renderer = ImageRenderer(self.ws, kitty=False)
                rows = chafa_renderer.render("Схема", "chart.png", 40)
                assert rows is not None
                self.assertGreaterEqual(len(rows), 4)
                caption_text = "".join(v for _, v in rows[-1])
                self.assertIn("🖼 Схема · chart.png", caption_text)
