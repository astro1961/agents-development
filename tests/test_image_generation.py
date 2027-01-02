"""Opt-in cloud transport, explicit confirmation, and failure boundaries."""

import base64
import io
import json
import os
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.core import run_task
from agent.guard import TaskEvents
from agent.image_generation import MAX_RESPONSE, GenerationError, generate
from agent.providers import Answer
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import InvalidArguments, RejectedArguments, ToolCall
from agent.ui.modals import format_approval_preview

PROMPT = "Бумажные горы и солнце"
CALL = ToolCall("image_generate", {"path": "private-name.png", "prompt": PROMPT})
RASTER = b"\x89PNG\r\n\x1a\nexample"
ENCODED = base64.b64encode(RASTER).decode("ascii")


class ImageGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(self.root))
        self.profile = replace(
            load_profile(),
            workspace=self.root,
            toolsets=("files", "graphics"),
            confirm_tools=frozenset(),
        )
        self.transport = self.enterContext(patch("agent.image_generation.HTTPSConnection"))
        self.conn = self.transport.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.length = None
        self.keys = self.enterContext(patch("agent.image_generation.credential"))
        self.keys.side_effect = lambda url, name: (
            "a" * 32 if name.endswith("ACCOUNT_ID") else "test-credential"
        )
        self.enterContext(patch("agent.graphics.shutil.which", return_value="/usr/bin/magick"))
        self.reply({"success": True, "result": {"image": ENCODED}})

    def reply(self, body: object) -> None:
        self.response.read1.side_effect = io.BytesIO(json.dumps(body).encode()).read1

    def test_cloudflare_scope_and_no_body_logging(self) -> None:
        with self.assertLogs("agent", level="INFO") as watch:
            self.assertEqual(generate(CALL.arguments, time.monotonic() + 4), RASTER)
        self.assertNotIn(PROMPT, str(watch.output))
        self.assertNotIn("test-credential", str(watch.output))
        self.transport.assert_called_once()
        self.assertEqual(self.transport.call_args.args[0], "api.cloudflare.com")
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual(method, "POST")
        self.assertTrue(path.endswith("/ai/run/@cf/black-forest-labs/flux-1-schnell"))
        self.assertEqual(json.loads(body), {"prompt": PROMPT, "steps": 4})
        self.assertEqual(headers["Authorization"], "Bearer test-credential")
        self.conn.close.assert_called_once()

    def test_unknown_provider_and_stateless_explicit_request(self) -> None:
        with self.assertRaises(InvalidArguments):
            generate({**CALL.arguments, "provider": "unknown"}, time.monotonic() + 5)
        self.keys.assert_not_called()
        args = {**CALL.arguments, "provider": "gemini"}
        self.reply(
            {
                "steps": [
                    {"type": "thought"},
                    {"type": "model_output", "content": [{"type": "image", "data": ENCODED}]},
                ]
            }
        )
        self.assertEqual(generate(args, time.monotonic() + 5), RASTER)
        self.assertEqual(self.transport.call_args.args[0], "generativelanguage.googleapis.com")
        _, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual(path, "/v1beta/interactions")
        self.assertEqual(headers["x-goog-api-key"], "test-credential")
        self.assertNotIn("Authorization", headers)
        self.assertIs(json.loads(raw)["store"], False)
        self.assertNotIn("private-name", raw.decode())

    def test_secret_malformed_text_and_missing_key_cannot_be_sent(self) -> None:
        for text in ("x" * 2049, "x\ry", "\x1b", ""):
            with self.assertRaises(InvalidArguments):
                generate({"prompt": text}, time.monotonic() + 2)
        with self.assertRaises(RejectedArguments):
            generate({"prompt": "password=not-a-real-credential"}, time.monotonic() + 5)
        self.keys.assert_not_called()
        self.keys.side_effect = None
        self.keys.return_value = ""
        with self.assertRaises(GenerationError):
            generate(CALL.arguments, time.monotonic() + 3)
        self.transport.assert_not_called()

    def test_rejects_redirect_quota_errors_bad_body_and_excess_data(self) -> None:
        for status in (302, 401, 403, 429, 503):
            self.response.status = status
            with self.assertRaises(GenerationError):
                generate(CALL.arguments, time.monotonic() + 3)
        self.assertEqual(self.conn.request.call_count, 5)
        self.response.status = 200
        for data in ("?", None, "https://example.org/foo"):
            self.reply({"success": True, "result": {"image": data}})
            with self.assertRaises(GenerationError):
                generate(CALL.arguments, time.monotonic() + 4)
        self.response.length = MAX_RESPONSE + 1
        with self.assertRaises(GenerationError):
            generate(CALL.arguments, time.monotonic() + 4)
        self.response.length = None
        self.response.read1.side_effect = io.BytesIO(b"x" * (MAX_RESPONSE + 1)).read1
        with self.assertRaises(GenerationError):
            generate(CALL.arguments, time.monotonic() + 4)

    def test_explicit_approval_required_no_cloud_on_refusal_or_collision(self) -> None:
        preview = "".join(v for _, v, *_ in format_approval_preview(CALL))
        self.assertIn("cloudflare", preview)
        self.assertIn(PROMPT, preview)
        self.assertIn("private-name.png", preview)
        for decision in (None, False, True):
            if decision:
                (self.root / "private-name.png").write_bytes(b"old")
            with open_session(self.profile) as session:
                model = Mock()
                model.complete.side_effect = [CALL, Answer("ок")]
                on_image = Mock()
                run_task(
                    "создай",
                    session,
                    model,
                    approve=Mock(return_value=decision) if decision is not None else None,
                    events=TaskEvents(on_image=on_image),
                )
                on_image.assert_not_called()
        self.assertEqual((self.root / "private-name.png").read_bytes(), b"old")
        self.transport.assert_not_called()

    def test_protocol_dispatch_and_custom_registry_image_models(self) -> None:
        import agent.config as cfg
        import agent.image_generation as ig

        self.assertFalse(hasattr(ig, "MODELS"))
        custom = self.root / "models.toml"
        custom.write_text(
            """
[defaults]
chat_model = "chat1"
image_model = "acme_cf"

[providers.acme_cf_prov]
base_url = "https://cf.acme.example/client/v4/accounts/{account_id}/ai/v1"
api_key_env = "ACME_CF_TOKEN"
account_id_env = "ACME_CF_ACCOUNT"
protocol = "openai_chat"

[providers.acme_gem_prov]
base_url = "https://gem.acme.example/v1beta/openai"
api_key_env = "ACME_GEM_KEY"
protocol = "openai_chat"

[models.chat1]
provider = "acme_cf_prov"
name = "acme-chat"

[image_models.acme_cf]
provider = "acme_cf_prov"
protocol = "cloudflare_run"
name = "acme/flux-test"
free = true
aspect_ratios = ["1:1"]

[image_models.acme_gem]
provider = "acme_gem_prov"
protocol = "gemini_interactions"
name = "acme-image-v2"
free = true
aspect_ratios = ["1:1", "16:9"]
""",
            encoding="utf-8",
        )
        with patch.object(cfg, "MODELS_FILE", custom):
            self.keys.side_effect = lambda url, name: (
                "b" * 32 if name == "ACME_CF_ACCOUNT" else "acme-token"
            )
            self.reply({"success": True, "result": {"image": ENCODED}})
            self.assertEqual(
                generate({"prompt": PROMPT, "provider": "acme_cf"}, time.monotonic() + 5), RASTER
            )
            self.assertEqual(self.transport.call_args.args[0], "cf.acme.example")
            _, path, _, _ = self.conn.request.call_args.args
            self.assertEqual(path, f"/client/v4/accounts/{'b' * 32}/ai/run/acme/flux-test")

            self.reply(
                {
                    "steps": [
                        {"type": "model_output", "content": [{"type": "image", "data": ENCODED}]}
                    ]
                }
            )
            self.assertEqual(
                generate({"prompt": PROMPT, "provider": "acme_gem"}, time.monotonic() + 5), RASTER
            )
            self.assertEqual(self.transport.call_args.args[0], "gem.acme.example")
            _, path, raw, headers = self.conn.request.call_args.args
            self.assertEqual(path, "/v1beta/interactions")
            self.assertEqual(json.loads(raw)["model"], "acme-image-v2")
            self.assertEqual(headers["x-goog-api-key"], "acme-token")

    def test_single_resolver_priority_paid_guard_and_no_agent_gemini_images(self) -> None:
        import agent.config as cfg
        from agent.image_generation import available_image_models, resolve_image_model

        custom = self.root / "models.toml"
        custom.write_text(
            """
[defaults]
chat_model = "free_chat"
image_model = "def_img"

[providers.p1]
base_url = "https://p1.example/client/v4/accounts/{account_id}/ai/v1"
api_key_env = "P1_TOKEN"
account_id_env = "P1_ACCOUNT_ID"
protocol = "openai_chat"

[providers.p2]
base_url = "https://p2.example/v1beta/openai"
api_key_env = "P2_KEY"
protocol = "openai_chat"

[models.free_chat]
provider = "p1"
name = "chat-free"
image_model = "preset_free"

[models.paid_chat]
provider = "p2"
name = "chat-paid"
image_model = "preset_paid"

[image_models.def_img]
provider = "p1"
protocol = "cloudflare_run"
name = "def/flux"
free = true
aspect_ratios = ["1:1"]

[image_models.preset_free]
provider = "p2"
protocol = "gemini_interactions"
name = "free-art"
free = true
aspect_ratios = ["1:1"]

[image_models.preset_paid]
provider = "p2"
protocol = "gemini_interactions"
name = "paid-art"
free = false
aspect_ratios = ["1:1"]
""",
            encoding="utf-8",
        )
        with patch.object(cfg, "MODELS_FILE", custom):
            # All keys present: settings > free preset > default; paid preset never auto-selected.
            self.assertEqual(
                resolve_image_model(settings_image_model="preset_paid", chat_model_key="free_chat"),
                "preset_paid",
            )
            self.assertEqual(
                resolve_image_model(settings_image_model=None, chat_model_key="free_chat"),
                "preset_free",
            )
            self.assertEqual(
                resolve_image_model(settings_image_model=None, chat_model_key="paid_chat"),
                "def_img",
            )
            self.assertEqual(available_image_models(), ("def_img", "preset_free", "preset_paid"))
            # Only p2 key present: paid_chat cannot auto-select preset_paid, def_img has no key.
            self.keys.side_effect = lambda url, name: "p2-key" if name == "P2_KEY" else ""
            with patch.dict(os.environ, {"AGENT_GEMINI_IMAGES": "1"}):
                self.assertIsNone(
                    resolve_image_model(settings_image_model=None, chat_model_key="paid_chat")
                )
            # Selected model missing key never silently falls back to another model.
            self.assertIsNone(
                resolve_image_model(settings_image_model="def_img", chat_model_key="free_chat")
            )

    def test_no_keys_omits_tool_even_with_confirm_tools_and_never_approves(self) -> None:
        self.keys.side_effect = None
        self.keys.return_value = ""
        profile = replace(self.profile, confirm_tools=frozenset({"image_generate"}))
        with open_session(profile) as session:
            self.assertNotIn("image_generate", {t.name for t in session.tools})
            approve = Mock(return_value=True)
            model = Mock()
            model.complete.side_effect = [CALL, Answer("нет ключа")]
            run_task("нарисуй", session, model, approve=approve)
            approve.assert_not_called()
            self.transport.assert_not_called()

    def test_resolved_image_model_written_before_approval_matches_preview_and_key(self) -> None:
        from agent.checkpoint import operation_key

        self.reply(
            {"steps": [{"type": "model_output", "content": [{"type": "image", "data": ENCODED}]}]}
        )
        seen_calls: list[ToolCall] = []

        def approve_cb(call: ToolCall) -> bool:
            seen_calls.append(call)
            return True

        with (
            patch("agent.image_generation.load_settings", return_value={"image_model": "gemini"}),
            patch("agent.graphics.normalize_png", side_effect=lambda data, _t: data),
            open_session(self.profile) as session,
        ):
            model = Mock()
            model.complete.side_effect = [CALL, Answer("готово")]
            run_task("нарисуй", session, model, approve=approve_cb)

        self.assertEqual(len(seen_calls), 1)
        approved_call = seen_calls[0]
        self.assertEqual(approved_call.arguments.get("provider"), "gemini")
        preview = "".join(v for _, v, *_ in format_approval_preview(approved_call))
        self.assertIn("gemini", preview)
        self.assertIn("gemini-3.1-flash-image", preview)
        expected_call = ToolCall(
            "image_generate", {"path": "private-name.png", "prompt": PROMPT, "provider": "gemini"}
        )
        self.assertEqual(operation_key(approved_call), operation_key(expected_call))
        self.assertEqual(self.transport.call_args.args[0], "generativelanguage.googleapis.com")

    def test_settings_allowlist_and_image_model_command(self) -> None:
        from contextlib import redirect_stdout

        from agent.chat import chat_loop
        from agent.demo import DemoProvider
        from agent.storage import load_settings, save_settings

        pid = self.profile.profile_id
        save_settings(pid, {"image_model": "gemini"})
        self.assertEqual(load_settings(pid).get("image_model"), "gemini")
        save_settings(pid, {"image_model": "../bad/path"})
        self.assertEqual(load_settings(pid).get("image_model"), "gemini")
        save_settings(pid, {"image_model": None})
        self.assertNotIn("image_model", load_settings(pid))

        out = io.StringIO()
        cmds = "/image-model\n/image-model gemini\n/settings\n/exit\n"
        with (
            patch("agent.chat._build_provider", return_value=DemoProvider()),
            open_session(self.profile) as session,
            patch("sys.stdin", io.StringIO(cmds)),
            redirect_stdout(out),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        text = out.getvalue()
        self.assertIn("free", text)
        self.assertIn("paid", text)
        self.assertIn("gemini", text)
        self.assertIn("cloudflare", text)
        self.assertEqual(load_settings(pid).get("image_model"), "gemini")

        out_auto = io.StringIO()
        with (
            patch("agent.chat._build_provider", return_value=DemoProvider()),
            open_session(self.profile) as session,
            patch("sys.stdin", io.StringIO("/image-model auto\n/exit\n")),
            redirect_stdout(out_auto),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        self.assertNotIn("image_model", load_settings(pid))

        # Selecting a model without configured credentials is rejected and not saved.
        self.keys.side_effect = None
        self.keys.return_value = ""
        out2 = io.StringIO()
        with (
            patch("agent.chat._build_provider", return_value=DemoProvider()),
            open_session(self.profile) as session,
            patch("sys.stdin", io.StringIO("/image-model gemini\n/exit\n")),
            redirect_stdout(out2),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        self.assertNotIn("image_model", load_settings(pid))
        self.assertIn("ключ", out2.getvalue().casefold())

    def test_aspect_ratio_multiline_prompt_and_last_image_selection(self) -> None:
        # Multiline prompt is allowed (while ESC/CR remain rejected).
        multiline = "Горы на рассвете\nМягкий тёплый свет"
        self.reply({"success": True, "result": {"image": ENCODED}})
        self.assertEqual(
            generate(
                {"prompt": multiline, "provider": "cloudflare", "aspect_ratio": "1:1"},
                time.monotonic() + 5,
            ),
            RASTER,
        )
        self.assertEqual(json.loads(self.conn.request.call_args.args[2])["prompt"], multiline)

        # Unsupported aspect_ratio raises explicit InvalidArguments before network/keys.
        self.keys.reset_mock()
        with self.assertRaises(InvalidArguments) as ctx:
            generate(
                {"prompt": PROMPT, "provider": "cloudflare", "aspect_ratio": "16:9"},
                time.monotonic() + 5,
            )
        self.assertIn("1:1", str(ctx.exception))
        self.keys.assert_not_called()

        with self.assertRaises(InvalidArguments):
            generate(
                {"prompt": PROMPT, "provider": "gemini", "aspect_ratio": "21:9"},
                time.monotonic() + 5,
            )

        # Gemini accepts 16:9 in response_format and returns the LAST image from steps.
        first_img = base64.b64encode(b"\x89PNG\r\n\x1a\ndraft").decode("ascii")
        final_bytes = b"\x89PNG\r\n\x1a\nfinal-output"
        final_img = base64.b64encode(final_bytes).decode("ascii")
        self.reply(
            {
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "image", "data": first_img}],
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "text", "text": "refined"},
                            {"type": "image", "data": final_img},
                        ],
                    },
                ]
            }
        )
        result = generate(
            {"prompt": multiline, "provider": "gemini", "aspect_ratio": "16:9"},
            time.monotonic() + 5,
        )
        self.assertEqual(result, final_bytes)
        sent = json.loads(self.conn.request.call_args.args[2])
        self.assertEqual(sent["response_format"]["aspect_ratio"], "16:9")
        self.assertEqual(sent["input"][0]["text"], multiline)

    def test_missing_magick_omits_image_generate_and_explains_in_image_model_cmd(self) -> None:
        from contextlib import redirect_stdout

        from agent.chat import chat_loop
        from agent.demo import DemoProvider

        with patch("agent.graphics.shutil.which", return_value=None):
            profile = replace(self.profile, confirm_tools=frozenset({"image_generate"}))
            with open_session(profile) as session:
                self.assertNotIn("image_generate", {t.name for t in session.tools})
                out = io.StringIO()
                with (
                    patch("agent.chat._build_provider", return_value=DemoProvider()),
                    patch("sys.stdin", io.StringIO("/image-model\n/exit\n")),
                    redirect_stdout(out),
                ):
                    self.assertEqual(chat_loop(session, {}), 0)
            self.assertIn("magick", out.getvalue().casefold())

    def test_sync_image_tool_preserves_session_private_guard(self) -> None:
        from agent.storage import save_settings

        # Start with only Gemini (paid) key so image_generate is initially omitted in auto mode.
        self.keys.side_effect = lambda url, name: "gem-key" if name == "GOOGLE_API_KEY" else ""
        (self.root / "secret_note.txt").write_text("внутренний документ\n", encoding="utf-8")
        profile = replace(
            self.profile,
            toolsets=("files", "web", "graphics"),
            confirm_tools=frozenset(),
        )
        with (
            patch("agent.web._tavily", return_value=[]) as tavily,
            open_session(profile) as session,
        ):
            self.assertNotIn("image_generate", {t.name for t in session.tools})
            # 1. Reading a local file marks the session private.
            read_call = ToolCall("file_read", {"path": "secret_note.txt"})
            model1 = Mock()
            model1.complete.side_effect = [read_call, Answer("Прочитано.")]
            res1 = run_task("прочитай файл", session, model1)
            self.assertEqual(res1.status, "ok")
            self.assertTrue(session.guard.session_private)

            # 2. Enabling image_generate via /image-model gemini must NOT reset session_private.
            save_settings(profile.profile_id, {"image_model": "gemini"})
            session.sync_image_tool()
            self.assertIn("image_generate", {t.name for t in session.tools})
            self.assertTrue(session.guard.session_private)

            # 3. Subsequent web_search MUST still require user approval.
            approve = Mock(return_value=False)
            web_call = ToolCall("web_search", {"query": "public news"})
            model2 = Mock()
            model2.complete.side_effect = [web_call, Answer("Без веба.")]
            run_task("поищи новости", session, model2, approve=approve)
            approve.assert_called_once()
            tavily.assert_not_called()

    def test_image_model_command_reports_save_failure_and_missing_magick_on_switch(self) -> None:
        from contextlib import redirect_stdout

        from agent.chat import chat_loop
        from agent.demo import DemoProvider

        # When settings persistence fails, neither /image-model <name> nor auto claims success.
        out_err = io.StringIO()
        with (
            patch("agent.chat._build_provider", return_value=DemoProvider()),
            patch("agent.chat.save_settings", side_effect=OSError("read-only")),
            open_session(self.profile) as session,
            patch("sys.stdin", io.StringIO("/image-model gemini\n/image-model auto\n/exit\n")),
            redirect_stdout(out_err),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        text_err = out_err.getvalue()
        self.assertNotIn("выбрана:", text_err)
        self.assertNotIn("auto →", text_err)
        self.assertEqual(text_err.count("Не удалось сохранить"), 2)

        # Switching model when magick is missing explicitly warns that image_generate is disabled.
        out_magick = io.StringIO()
        with (
            patch("agent.chat._build_provider", return_value=DemoProvider()),
            patch("agent.graphics.shutil.which", return_value=None),
            open_session(self.profile) as session,
            patch("sys.stdin", io.StringIO("/image-model gemini\n/exit\n")),
            redirect_stdout(out_magick),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        self.assertIn("magick", out_magick.getvalue().casefold())

    def test_image_generate_schema_hides_provider_and_tracks_active_aspect_ratios(self) -> None:
        from agent.storage import save_settings

        with open_session(self.profile) as session:
            spec = next(t for t in session.tools if t.name == "image_generate")
            self.assertNotIn("provider", spec.parameters)
            ar = spec.parameters["aspect_ratio"]
            self.assertEqual(ar.kind, "enum")
            self.assertEqual(ar.choices, ("1:1",))
            self.assertNotIn("16:9", ar.description)

            # LLM trying to pass provider or unsupported aspect_ratio is rejected before confirm().
            approve = Mock(return_value=True)
            bad_provider = ToolCall(
                "image_generate", {"path": "a.png", "prompt": PROMPT, "provider": "gemini"}
            )
            bad_ratio = ToolCall(
                "image_generate", {"path": "a.png", "prompt": PROMPT, "aspect_ratio": "16:9"}
            )
            model = Mock()
            model.complete.side_effect = [bad_provider, bad_ratio, Answer("ок")]
            run_task("нарисуй", session, model, approve=approve)
            approve.assert_not_called()
            self.transport.assert_not_called()

            # Switching active image model updates aspect_ratio enum choices live.
            save_settings(self.profile.profile_id, {"image_model": "gemini"})
            session.sync_image_tool()
            updated = next(t for t in session.tools if t.name == "image_generate")
            self.assertEqual(
                updated.parameters["aspect_ratio"].choices, ("1:1", "3:4", "4:3", "9:16", "16:9")
            )

    def test_cloudflare_request_params_come_from_registry_not_hardcoded_steps(self) -> None:
        import agent.config as cfg
        from agent.config import load_registry

        custom = self.root / "models_params.toml"
        custom.write_text(
            """
[defaults]
chat_model = "c1"
image_model = "m_custom"

[providers.p1]
base_url = "https://cf.acme.example/client/v4/accounts/{account_id}/ai/v1"
api_key_env = "P1_TOKEN"
account_id_env = "P1_ACCOUNT_ID"
protocol = "openai_chat"

[models.c1]
provider = "p1"
name = "chat-1"

[image_models.m_custom]
provider = "p1"
protocol = "cloudflare_run"
name = "acme/sdxl"
free = true
aspect_ratios = ["1:1"]
params = { num_steps = 8, guidance = 7.5 }

[image_models.m_bare]
provider = "p1"
protocol = "cloudflare_run"
name = "acme/bare"
free = true
aspect_ratios = ["1:1"]
""",
            encoding="utf-8",
        )
        with patch.object(cfg, "MODELS_FILE", custom):
            self.reply({"success": True, "result": {"image": ENCODED}})
            generate({"prompt": PROMPT, "provider": "m_custom"}, time.monotonic() + 5)
            self.assertEqual(
                json.loads(self.conn.request.call_args.args[2]),
                {"prompt": PROMPT, "num_steps": 8, "guidance": 7.5},
            )
            self.reply({"success": True, "result": {"image": ENCODED}})
            generate({"prompt": PROMPT, "provider": "m_bare"}, time.monotonic() + 5)
            self.assertEqual(
                json.loads(self.conn.request.call_args.args[2]),
                {"prompt": PROMPT},
            )

        bad_params = custom.read_text(encoding="utf-8").replace(
            "params = { num_steps = 8, guidance = 7.5 }",
            'params = { prompt = "hijack" }',
        )
        bad_path = self.root / "models_bad_params.toml"
        bad_path.write_text(bad_params, encoding="utf-8")
        with self.assertRaises(ValueError):
            load_registry(bad_path)

    def test_unavailable_image_generation_explained_in_prompt_and_banner(self) -> None:
        from contextlib import redirect_stdout

        from agent.chat import chat_loop
        from agent.demo import DemoProvider

        # 1. Only paid Gemini key configured: prompt and banner suggest /image-model gemini.
        self.keys.side_effect = lambda url, name: "gem-key" if name == "GOOGLE_API_KEY" else ""
        gemini_profile = replace(load_profile(model="gemini"), workspace=self.root)
        with open_session(gemini_profile) as session:
            self.assertNotIn("image_generate", {t.name for t in session.tools})
            instructions = session.request("нарисуй кота").instructions
            self.assertIn("/image-model gemini", instructions)
            out = io.StringIO()
            with (
                patch("agent.chat._build_provider", return_value=DemoProvider()),
                patch("sys.stdin", io.StringIO("/exit\n")),
                redirect_stdout(out),
            ):
                self.assertEqual(chat_loop(session, {}), 0)
            self.assertIn("/image-model gemini", out.getvalue())

        # 2. Missing magick explains magick in prompt and banner.
        self.keys.side_effect = lambda url, name: (
            "a" * 32 if name.endswith("ACCOUNT_ID") else "test-credential"
        )
        with (
            patch("agent.graphics.shutil.which", return_value=None),
            open_session(gemini_profile) as session,
        ):
            self.assertIn("magick", session.request("нарисуй").instructions.casefold())
            out_m = io.StringIO()
            with (
                patch("agent.chat._build_provider", return_value=DemoProvider()),
                patch("sys.stdin", io.StringIO("/exit\n")),
                redirect_stdout(out_m),
            ):
                self.assertEqual(chat_loop(session, {}), 0)
            self.assertIn("magick", out_m.getvalue().casefold())

        # 3. When image_generate IS available, no unavailability notice is injected.
        with open_session(gemini_profile) as session:
            self.assertIn("image_generate", {t.name for t in session.tools})
            self.assertNotIn("отключена:", session.request("нарисуй").instructions)
