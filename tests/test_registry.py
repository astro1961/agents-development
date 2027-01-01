"""Tests for the unified provider/model/image_model registry and preset payload snapshots."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import load_models
from agent.llm import payload
from agent.providers import Message, Request
from agent.tools import ToolCall


def _sample_messages() -> tuple[Message, ...]:
    calls = (
        ToolCall("calculate", {"expression": "1+1"}, "c1", "sig-1"),
        ToolCall("calculate", {"expression": "2+2"}, "c2", "sig-2"),
    )
    return (
        Message("user", "q"),
        Message("assistant", "", tool_calls=calls),
        Message("tool", "2", tool_call_id="c1", tool_name="calculate"),
        Message("tool", "4", tool_call_id="c2", tool_name="calculate"),
    )


_STD_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "1+1"}'},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'},
            },
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "2"},
    {"role": "tool", "tool_call_id": "c2", "content": "4"},
]

_SINGLE_TOOL_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "1+1"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "2"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "4"},
]

_THOUGHT_SIG_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "1+1"}'},
                "extra_content": {"google": {"thought_signature": "sig-1"}},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'},
                "extra_content": {"google": {"thought_signature": "sig-2"}},
            },
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "2"},
    {"role": "tool", "tool_call_id": "c2", "content": "4"},
]

_EXPECTED_SNAPSHOTS: dict[tuple[str, bool], dict[str, object]] = {
    ("nvidia", False): {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "messages": _STD_MESSAGES,
        "max_tokens": 8192,
    },
    ("nvidia", True): {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "messages": _STD_MESSAGES,
        "max_tokens": 8192,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    ("alibaba", False): {
        "model": "qwen-flash",
        "messages": _STD_MESSAGES,
        "max_tokens": 8192,
        "temperature": 0,
    },
    ("alibaba", True): {
        "model": "qwen-flash",
        "messages": _STD_MESSAGES,
        "max_tokens": 8192,
        "temperature": 0,
    },
    ("cloudflare", False): {
        "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "messages": _SINGLE_TOOL_MESSAGES,
        "max_tokens": 8192,
        "temperature": 0,
    },
    ("cloudflare", True): {
        "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "messages": _SINGLE_TOOL_MESSAGES,
        "max_tokens": 8192,
        "temperature": 0,
    },
    ("gemini", False): {
        "model": "gemini-3.1-flash-lite",
        "messages": _THOUGHT_SIG_MESSAGES,
        "max_tokens": 8192,
    },
    ("gemini", True): {
        "model": "gemini-3.1-flash-lite",
        "messages": _THOUGHT_SIG_MESSAGES,
        "max_tokens": 8192,
    },
    ("gemini35", False): {
        "model": "gemini-3.5-flash-lite",
        "messages": _THOUGHT_SIG_MESSAGES,
        "max_tokens": 8192,
    },
    ("gemini35", True): {
        "model": "gemini-3.5-flash-lite",
        "messages": _THOUGHT_SIG_MESSAGES,
        "max_tokens": 8192,
    },
    ("local", False): {
        "model": "qwen3:8b",
        "messages": _STD_MESSAGES,
        "max_tokens": 4096,
        "temperature": 0,
        "reasoning_effort": "none",
    },
    ("local", True): {
        "model": "qwen3:8b",
        "messages": _STD_MESSAGES,
        "max_tokens": 4096,
        "temperature": 0,
        "reasoning_effort": "none",
    },
    ("demo", False): {
        "model": "demo",
        "messages": _STD_MESSAGES,
        "max_tokens": 2048,
    },
    ("demo", True): {
        "model": "demo",
        "messages": _STD_MESSAGES,
        "max_tokens": 2048,
    },
}


class RegistryTests(unittest.TestCase):
    def test_preset_payload_snapshots_unchanged(self) -> None:
        from agent.config import load_profile

        presets = load_models()
        msgs = _sample_messages()
        for (key, final_only), expected in _EXPECTED_SNAPSHOTS.items():
            with self.subTest(preset=key, final_only=final_only):
                req = Request("sys", msgs, (), model=presets[key].model, final_only=final_only)
                self.assertEqual(payload(req), expected)
                profile_req = Request(
                    "sys", msgs, (), model=load_profile(model=key).model, final_only=final_only
                )
                self.assertEqual(payload(profile_req), expected)

    def test_load_registry_sections_and_fields(self) -> None:
        from agent.config import load_registry

        reg = load_registry()
        self.assertEqual(reg.defaults.chat_model, "nvidia")
        self.assertEqual(reg.defaults.image_model, "cloudflare")

        self.assertIn("nvidia", reg.providers)
        self.assertEqual(reg.providers["nvidia"].protocol, "openai_chat")
        self.assertEqual(reg.providers["nvidia"].thinking_style, "chat_template")
        self.assertEqual(reg.providers["nvidia"].api_key_env, "NVIDIA_API_KEY")
        self.assertEqual(reg.providers["nvidia"].key_file, "llm/providers.env")
        self.assertEqual(reg.providers["nvidia"].base_url, "https://integrate.api.nvidia.com/v1")

        cf = reg.providers["cloudflare"]
        self.assertEqual(cf.account_id_env, "CLOUDFLARE_ACCOUNT_ID")
        self.assertTrue(cf.single_tool_call)
        self.assertTrue(cf.numeric_workaround)
        self.assertFalse(cf.thought_signature)

        gem = reg.providers["gemini"]
        self.assertTrue(gem.thought_signature)
        self.assertFalse(gem.single_tool_call)

        self.assertEqual(reg.models["cloudflare"].image_model, "cloudflare")
        self.assertEqual(reg.models["gemini"].image_model, "gemini")
        self.assertIsNone(reg.models["alibaba"].image_model)

        cf_img = reg.image_models["cloudflare"]
        self.assertEqual(cf_img.provider, "cloudflare")
        self.assertEqual(cf_img.protocol, "cloudflare_run")
        self.assertTrue(cf_img.free)
        self.assertIn("1:1", cf_img.aspect_ratios)

        gem_img = reg.image_models["gemini"]
        self.assertEqual(gem_img.provider, "gemini")
        self.assertEqual(gem_img.protocol, "gemini_interactions")
        self.assertFalse(gem_img.free)
        self.assertIn("16:9", gem_img.aspect_ratios)

    def test_custom_registry_adds_provider_and_model_without_code_changes(self) -> None:
        from agent.config import load_registry

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.toml"
            path.write_text(
                """
[defaults]
chat_model = "custom"
image_model = "img1"

[providers.acme]
base_url = "https://api.acme.example/v1"
api_key_env = "ACME_API_KEY"
key_file = "acme.env"
protocol = "openai_chat"
thinking_style = "chat_template"
single_tool_call = true
thought_signature = true
numeric_workaround = true

[models.custom]
provider = "acme"
name = "acme-model-1"
max_tokens = 4096
temperature = 0.2
image_model = "img1"

[image_models.img1]
provider = "acme"
protocol = "gemini_interactions"
name = "acme-image-1"
free = true
aspect_ratios = ["1:1", "4:3"]
""",
                encoding="utf-8",
            )
            reg = load_registry(path)
            self.assertEqual(reg.defaults.chat_model, "custom")
            preset = load_models(path)["custom"]
            self.assertEqual(preset.model.name, "acme-model-1")
            self.assertEqual(preset.model.base_url, "https://api.acme.example/v1")
            self.assertEqual(preset.model.api_key_env, "ACME_API_KEY")
            self.assertEqual(preset.model.thinking_style, "chat_template")
            self.assertTrue(preset.model.single_tool_call)
            self.assertTrue(preset.model.thought_signature)
            self.assertTrue(preset.model.numeric_workaround)
            self.assertEqual(preset.image_model, "img1")

    def test_registry_validation_rejects_invalid_configs(self) -> None:
        from agent.config import load_registry

        valid = """
[defaults]
chat_model = "m1"
image_model = "im1"

[providers.p1]
base_url = "https://api.example.org/v1"
api_key_env = "P1_API_KEY"
key_file = "p1"
protocol = "openai_chat"

[models.m1]
provider = "p1"
name = "model-1"

[image_models.im1]
provider = "p1"
protocol = "cloudflare_run"
name = "img-1"
free = true
aspect_ratios = ["1:1"]
"""
        bad_cases = [
            valid + "\n[extra]\na = 1\n",
            valid.replace('chat_model = "m1"', 'chat_model = "missing"'),
            valid.replace('image_model = "im1"', 'image_model = "missing"'),
            valid.replace('provider = "p1"', 'provider = "unknown"', 1),
            valid.replace('protocol = "openai_chat"', 'protocol = "bogus"'),
            valid.replace('key_file = "p1"', 'key_file = "../secret"'),
            valid.replace('key_file = "p1"', 'key_file = "/etc/passwd"'),
            valid.replace("free = true", ""),
            valid.replace('aspect_ratios = ["1:1"]', 'aspect_ratios = ["wide"]'),
            valid.replace(
                'base_url = "https://api.example.org/v1"',
                'base_url = "https://api.example.org/{account_id}/v1"',
            ),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.toml"
            for idx, content in enumerate(bad_cases):
                with self.subTest(case=idx):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_registry(path)

    def test_no_default_model_constants_and_required_model_name(self) -> None:
        import agent.config as cfg
        import agent.llm as llm
        from agent.config import DEFAULT_PROFILE, Model, load_profile

        self.assertFalse(hasattr(cfg, "DEFAULT_MODEL"))
        self.assertFalse(hasattr(llm, "MODEL"))
        with self.assertRaises(TypeError):
            Model()  # type: ignore[call-arg]
        with TemporaryDirectory() as tmp:
            custom_models = Path(tmp) / "models.toml"
            custom_models.write_text(
                """
[defaults]
chat_model = "custom"
image_model = "img1"

[providers.acme]
base_url = "https://api.acme.example/v1"
api_key_env = "ACME_API_KEY"
protocol = "openai_chat"

[models.custom]
provider = "acme"
name = "acme-default-chat"

[image_models.img1]
provider = "acme"
protocol = "cloudflare_run"
name = "acme-image"
free = true
aspect_ratios = ["1:1"]
""",
                encoding="utf-8",
            )
            profile = load_profile(DEFAULT_PROFILE, models_path=custom_models)
            self.assertEqual(profile.model_key, "custom")
            self.assertEqual(profile.model.name, "acme-default-chat")

    def test_no_nvidia_provider_class_or_provider_type(self) -> None:
        import agent.llm as llm
        from agent.config import load_profile, model_preset
        from agent.harness import Session
        from agent.runtime import open_session

        self.assertFalse(hasattr(llm, "NVIDIAProvider"))
        preset = model_preset("nvidia")
        self.assertEqual(preset.provider, "openai_chat")
        self.assertEqual(preset.model.thinking_style, "chat_template")
        self.assertEqual(preset.model.base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(preset.model.api_key_env, "NVIDIA_API_KEY")

        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "legacy.toml"
            bad.write_text('provider="nvidia"\ninstructions="x"\ntools=[]\n[model]\nname="m"\n')
            with self.assertRaises(ValueError):
                load_profile(bad)

        with open_session(load_profile()) as session:
            self.assertIsInstance(session, Session)
            with self.assertRaises(ValueError):
                session.set_model("nvidia", preset.model, "nvidia")

    def test_llm_transport_uses_provider_flags_not_hardcoded_names_or_hosts(self) -> None:
        import io
        import json
        from unittest.mock import patch

        from agent.config import Model
        from agent.llm import OpenAICompatibleProvider
        from agent.providers import Answer, ProviderFailure

        msgs = _sample_messages()
        # 1. single_tool_call controls splitting regardless of model name.
        split_model = Model(name="any-model", single_tool_call=True)
        self.assertEqual(
            payload(Request("sys", msgs, (), model=split_model))["messages"],
            _SINGLE_TOOL_MESSAGES,
        )
        batched_model = Model(
            name="@cf/meta/llama-3.3-70b-instruct-fp8-fast", single_tool_call=False
        )
        self.assertEqual(
            payload(Request("sys", msgs, (), model=batched_model))["messages"],
            _STD_MESSAGES,
        )

        # 2. thought_signature controls extra_content regardless of base_url.
        sig_model = Model(
            name="any-model", base_url="https://other.example/v1", thought_signature=True
        )
        self.assertEqual(
            payload(Request("sys", msgs, (), model=sig_model))["messages"],
            _THOUGHT_SIG_MESSAGES,
        )
        no_sig_model = Model(
            name="any-model",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            thought_signature=False,
        )
        self.assertEqual(
            payload(Request("sys", msgs, (), model=no_sig_model))["messages"],
            _STD_MESSAGES,
        )

        # 3. thinking_style controls chat_template_kwargs vs reasoning_effort.
        no_url_reasoning = Model(name="m", thinking="low", thinking_style="reasoning_effort")
        self.assertEqual(
            payload(Request("sys", msgs, (), model=no_url_reasoning))["reasoning_effort"], "low"
        )
        self.assertNotIn(
            "chat_template_kwargs", payload(Request("sys", msgs, (), model=no_url_reasoning))
        )
        url_template = Model(
            name="m",
            base_url="https://other.example/v1",
            thinking="low",
            thinking_style="chat_template",
        )
        self.assertEqual(
            payload(Request("sys", msgs, (), model=url_template))["chat_template_kwargs"],
            {"enable_thinking": True},
        )

        # 4. numeric_workaround controls numeric SSE chunks regardless of hostname.
        chunks = [{"choices": [{"delta": {"content": v}}]} for v in (10, ",", 0, 5)] + [
            {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        ]
        stream_body = "".join(f"data: {json.dumps(c)}\n" for c in chunks) + "data: [DONE]\n"
        with patch("agent.llm.HTTPSConnection") as conn:
            reply = conn.return_value.getresponse.return_value
            reply.status = 200
            reply.readline = io.BytesIO(stream_body.encode()).readline
            parts: list[str] = []
            req_on = Request(
                "sys",
                (Message("user", "q"),),
                model=Model(name="any", numeric_workaround=True),
            )
            res = OpenAICompatibleProvider("https://other.example/v1", emit=parts.append).complete(
                req_on, timeout=1
            )
            self.assertEqual(res.decision, Answer("10,05"))

            reply.readline = io.BytesIO(stream_body.encode()).readline
            req_off = Request(
                "sys",
                (Message("user", "q"),),
                model=Model(name="any", numeric_workaround=False),
            )
            with self.assertRaises(ProviderFailure):
                OpenAICompatibleProvider(
                    "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1",
                    emit=parts.append,
                ).complete(req_off, timeout=1)

    def test_no_hermes_env_reading_and_unified_provider_builder(self) -> None:
        import os
        from unittest.mock import patch

        import agent.chat as chat
        import agent.runtime as runtime
        from agent.config import load_profile
        from agent.providers import ProviderFailure

        self.assertFalse(hasattr(chat, "api_key"))
        self.assertTrue(hasattr(runtime, "build_provider"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hermes = root / ".hermes"
            hermes.mkdir()
            (hermes / ".env").write_text("NVIDIA_API_KEY=legacy-hermes-secret\n")
            with patch.dict(os.environ, {"HOME": str(root)}, clear=True):
                profile = load_profile(model="nvidia")
                self.assertIsNone(runtime.build_provider(profile))
                self.assertIsNone(chat._build_provider(profile, None, None))
                with self.assertRaises(ProviderFailure):
                    runtime.provider_for(profile)
