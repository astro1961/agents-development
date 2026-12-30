"""Graphics integration uses synthetic data and never contacts a cloud service."""

import json
import shutil
import struct
import unittest
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.chart_image import chart_svg
from agent.config import load_profile
from agent.core import run_task
from agent.drawing import draw, parse_spec
from agent.files import Workspace
from agent.graphics import Graphics
from agent.llm import decode, payload, payload_size
from agent.markdown import attach_images, render_markdown
from agent.providers import Answer, Message, ProviderFailure, Request
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import ActionError, InvalidArguments, ToolCall
from agent.ui.modals import format_approval_preview

LOCAL = unittest.skipUnless(shutil.which("rsvg-convert"), "requires rsvg-convert")
CHART = json.dumps({"x": ["А", "Б", "В"], "series": [{"name": "Клики", "values": [2, 4, 3]}]})
CARD = json.dumps(
    {
        "width": 320,
        "height": 200,
        "layers": [{"type": "text", "x": 12, "y": 48, "text": "A < B & C"}],
    }
)
CALL = ToolCall("chart_image", {"path": "out/chart.png", "spec": CHART})


class GraphicsTests(unittest.TestCase):
    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(home))
        self.root = home / "work"
        self.root.mkdir()
        self.profile = replace(
            load_profile(),
            workspace=self.root,
            toolsets=("files", "graphics"),
            confirm_tools=frozenset(),
        )
        self.ws = Workspace(self.root)
        self.g = Graphics(self.ws)

    def test_layout_objects_survive_transport_and_history(self) -> None:
        def response(tool: str, arguments: str) -> bytes:
            call = {
                "type": "function",
                "id": "id",
                "function": {"name": tool, "arguments": arguments},
            }
            return json.dumps(
                {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
            ).encode()

        for tool in self.g.tools():
            name = tool.spec.name
            if name == "image_generate":
                self.assertNotIn("spec", tool.spec.parameters)
                continue
            with self.subTest(name=name):
                spec = json.loads(CHART if name == "chart_image" else CARD)
                args = {"path": "output.png", "spec": spec}
                call = decode(response(name, json.dumps(args))).decision
                assert isinstance(call, ToolCall)
                self.assertEqual(parse_spec(str(call.arguments["spec"])), spec)
                request = Request("test", (Message("assistant", tool_calls=(call,)),), (tool.spec,))
                body = payload(request)
                props = body["tools"][0]["function"]["parameters"]["properties"]
                self.assertEqual(props["spec"]["type"], "object")
                saved = body["messages"][1]["tool_calls"][0]["function"]["arguments"]
                self.assertEqual(json.loads(saved), args)
                self.assertEqual(
                    payload_size(request), len(json.dumps(body, ensure_ascii=False).encode())
                )
                for bad in (
                    '{"spec":{"layers":[],"layers":[]}}',
                    '{"spec":{"layers":[NaN]}}',
                    '{"spec":"',
                ):
                    with self.assertRaises(ProviderFailure):
                        decode(response(name, bad))

    def test_dark_card_has_readable_text_when_model_omits_fill(self) -> None:
        spec = json.loads(CARD)
        spec["background"] = "#121212"
        self.assertEqual(draw(spec)[-1].get("fill"), "#FFFFFF")
        spec["layers"][0]["fill"] = "#FECD88"
        self.assertEqual(draw(spec)[-1].get("fill"), "#FECD88")

    def test_explicit_group_and_mandatory_approval(self) -> None:
        with (
            self.assertRaises(ValueError),
            open_session(replace(self.profile, toolsets=("graphics",))),
        ):
            self.fail("graphics cannot be enabled without files")
        with open_session(replace(self.profile, toolsets=("files",))) as plain:
            self.assertNotIn("chart_image", {t.name for t in plain.tools})
        with open_session(self.profile) as session:
            self.assertIn("chart_image", {t.name for t in session.tools})
            model = Mock()
            model.complete.side_effect = [CALL, Answer("нет")]
            self.assertEqual(run_task("график", session, model).status, "approval_required")
            self.assertFalse((self.root / "out").exists())
        preview = "".join(text for _, text, *_ in format_approval_preview(CALL))
        self.assertIn("out/chart.png", preview)
        self.assertIn("Локальная", preview)

    def test_render_directs_photo_layers_to_compose_without_reading(self) -> None:
        spec = json.loads(CARD)
        spec["layers"] = [{"type": "image", "path": "photo.jpg"}]
        with self.assertRaisesRegex(InvalidArguments, "image_compose"):
            draw(spec)

    def test_reject_unsafe_inputs_before_io(self) -> None:
        for spec in ('{"layers":[],"layers":[]}', "not JSON", "[]", '{"text":"\\u0000"}'):
            with self.assertRaises(InvalidArguments):
                parse_spec(spec)
        for layer in (
            {"type": "script"},
            {
                "type": "rect",
                "x": 0,
                "y": 0,
                "width": 50,
                "height": 20,
                "fill": "url(file:///tmp/a)",
            },
            {"type": "circle", "x": 1, "y": 2, "radius": float("inf")},
            {"type": "text", "text": "a", "x": True, "y": 1},
            {"type": "image", "path": "x.png"},
        ):
            with self.assertRaises(InvalidArguments):
                draw({"layers": [layer]})
        with self.assertRaises(InvalidArguments):
            draw({"width": 10000, "layers": []})
        with self.assertRaisesRegex(
            InvalidArguments, r"Неизвестные поля \(circle\)\. Допустимы: .*radius"
        ):
            draw({"layers": [{"type": "circle", "cx": 100, "cy": 100, "r": 50}]})
        with self.assertRaisesRegex(
            InvalidArguments, r"Неизвестные поля \(text\)\. Допустимы: .*size"
        ):
            draw({"layers": [{"type": "text", "x": 10, "y": 50, "font_size": 24, "text": "Hi"}]})
        with self.assertRaises(InvalidArguments):
            chart_svg(CHART.replace("[2, 4, 3]", "[2, 3]"))
        outside = self.root.parent / "outside"
        outside.mkdir()
        (self.root / "link").symlink_to(outside)
        for path in ("link/x.png", "../x.png", "/tmp/x.png", ".env/x.png", "x.svg"):
            with self.assertRaises(InvalidArguments):
                self.g.create("image_render", {"path": path, "spec": CARD}, 3)
        self.assertFalse(list(outside.iterdir()))

    @LOCAL
    def test_png_modes_creation_only_and_metadata(self) -> None:
        for name, spec, wh in (
            ("chart_image", CHART, (1280, 720)),
            ("image_render", CARD, (320, 200)),
        ):
            path = self.root / (name + ".png")
            args = {"path": path.name, "spec": spec}
            self.assertNotIsInstance(self.g.create(name, args, 5), ActionError)
            png = path.read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", png[16:24]), wh)
            self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
            self.assertIsInstance(self.g.create(name, args, 5), ActionError)
            self.assertEqual(path.read_bytes(), png)

    @LOCAL
    def test_recovery_no_replay_and_hash_verification(self) -> None:
        with open_session(self.profile, chat=True) as session:
            model = Mock()
            model.complete.side_effect = [CALL, ProviderFailure("timeout")]
            result = run_task("нарисуй", session, model, approve=lambda c: True)
            self.assertEqual(result.status, "timeout")
            assert session.archive
            saved = (session.archive.path / f"{session.archive.id}.md").read_text()
            self.assertNotIn("Клики", saved)
        with open_session(self.profile, chat=True) as resumed:
            self.assertIn("✓ chart_image", resumed.local("/resume") or "")
            model.complete.side_effect = [CALL, ProviderFailure("timeout")]
            self.assertEqual(run_task("продолжи", resumed, model).tool_calls, 0)
        (self.root / "out/chart.png").write_bytes(b"changed")
        with open_session(self.profile, chat=True) as stale, self.assertRaises(ValueError):
            stale.local("/resume")

    @LOCAL
    @unittest.skipUnless(shutil.which("magick"), "requires magick")
    def test_compose_resize_and_reject_unsafe_sources(self) -> None:
        self.g.create("chart_image", CALL.arguments, 5)
        layer = {
            "type": "image",
            "path": "out/chart.png",
            "x": 10,
            "y": 5,
            "width": 240,
            "height": 120,
            "fit": "cover",
        }
        spec = {
            "width": 260,
            "height": 130,
            "layers": [layer, {"type": "circle", "x": 20, "y": 20, "radius": 10}],
        }

        def compose() -> str:
            return self.g.create(
                "image_compose", {"path": "merged.png", "spec": json.dumps(spec)}, 10
            )

        self.assertNotIsInstance(compose(), ActionError)
        merged = self.root / "merged.png"
        original = merged.read_bytes()
        self.assertEqual(struct.unpack(">II", original[16:24]), (260, 130))
        self.assertGreater(len(original), 1500)
        self.assertIsInstance(compose(), ActionError)
        merged.rename(self.root / "saved.png")
        (self.root / "unsafe.png").write_text("<svg/>")
        (self.root / "symlink.png").symlink_to(self.root / "saved.png")
        for path in ("unsafe.png", "symlink.png", "../x.png", "https://example.org/pic.jpg"):
            layer["path"] = path
            with self.assertRaises(InvalidArguments):
                compose()
            self.assertFalse(merged.exists())

    def test_delivery_handles_spaces_unclosed_fences_and_existing_links(self) -> None:
        text = attach_images("```text\nданные", ["условия (1).png"])
        seen: list[str] = []

        def render(alt: str, path: str, width: int) -> None:
            seen.append(path)

        render_markdown(text, image_renderer=render)
        self.assertEqual(seen, ["условия (1).png"])
        self.assertEqual(attach_images(text, seen), text)
        self.assertEqual(attach_images("![График](./a.png)", ["a.png"]), "![График](./a.png)")

    def test_missing_renderer_is_recoverable(self) -> None:
        with (
            patch("agent.graphics.shutil.which", return_value=None),
            self.assertRaisesRegex(InvalidArguments, "rsvg"),
        ):
            self.g.create("chart_image", CALL.arguments, 1)
        self.assertFalse((self.root / "out").exists())
