import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.chat import api_key
from agent.config import DEFAULT_PROFILE, load_profile
from agent.credentials import ALIBABA, CLOUDFLARE, NVIDIA, credential
from agent.nvidia import compatible_provider
from agent.providers import ProviderFailure
from agent.runtime import provider_for


class CredentialTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.root)}, clear=True))
        self.directory = self.root / ".env"
        (self.directory / "llm").mkdir(parents=True)
        (self.directory / "llm/providers.env").write_text(
            "export NVIDIA_API_KEY='example-nv' # test\n"
        )
        (self.directory / "alibaba").write_text("IGNORED=ignored\nALIBABA_API_KEY=example-ali\n")
        self.service_file = self.directory / "cloudflare-workers"
        self.service_file.write_text(
            "CLOUDFLARE_API_TOKEN=example-cf\nCLOUDFLARE_ACCOUNT_ID=" + "a" * 32
        )
        self.profiles = [
            load_profile(DEFAULT_PROFILE.with_name(name + ".toml"))
            for name in ("nvidia", "alibaba", "cloudflare")
        ]

    def test_opt_in_and_no_process_export(self) -> None:
        for profile in self.profiles:
            with self.assertRaises(ProviderFailure):
                provider_for(profile)
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        before = dict(os.environ)
        for profile in self.profiles:
            self.assertIsNotNone(provider_for(profile))
        self.assertEqual(api_key(), "example-nv")
        self.assertEqual(credential(ALIBABA, "ALIBABA_API_KEY"), "example-ali")
        self.assertEqual(credential(CLOUDFLARE, "CLOUDFLARE_API_TOKEN"), "example-cf")
        self.assertEqual(dict(os.environ), before)
        os.environ["NVIDIA_API_KEY"] = "override"
        self.assertEqual(credential(NVIDIA, "NVIDIA_API_KEY"), "override")

    def test_no_file_credential_for_arbitrary_endpoint_or_variable(self) -> None:
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        for url in ("https://api.example.org/v1", ALIBABA + "/other", NVIDIA, CLOUDFLARE):
            model = replace(self.profiles[1].model, base_url=url)
            self.assertIsNone(compatible_provider(model))
        self.assertEqual(credential(ALIBABA, "IGNORED"), "")
        alternate = self.root / "alternate"
        alternate.mkdir()
        (alternate / "alibaba").symlink_to(self.directory / "alibaba")
        os.environ["AGENT_ENV_DIR"] = str(alternate)
        self.assertEqual(credential(ALIBABA, "ALIBABA_API_KEY"), "")
        (self.root / ".hermes").mkdir()
        (self.root / ".hermes/.env").write_text("NVIDIA_API_KEY=other-account")
        self.assertEqual(api_key(), "")

    def test_account_id_only_in_transport(self) -> None:
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        model = self.profiles[2].model
        client = compatible_provider(model)
        assert client is not None
        self.assertIn("a" * 32, client.url.path)
        self.assertNotIn("a" * 32, str(model))
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = "../other"
        self.assertIsNone(compatible_provider(model))

    def test_reserved_env_names_are_bound_to_known_endpoints(self) -> None:
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        os.environ["ALIBABA_API_KEY"] = "ali-secret"
        os.environ["CLOUDFLARE_API_TOKEN"] = "cf-secret"
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = "b" * 32
        os.environ["CUSTOM_SERVER_KEY"] = "custom-secret"
        for name in (
            "NVIDIA_API_KEY",
            "ALIBABA_API_KEY",
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
        ):
            self.assertEqual(credential("https://untrusted.invalid/v1", name), "")
        self.assertIsNone(
            compatible_provider(
                replace(self.profiles[1].model, base_url="https://untrusted.invalid/v1")
            )
        )
        self.assertEqual(
            credential("https://custom.example.org/v1", "CUSTOM_SERVER_KEY"), "custom-secret"
        )
        os.environ["TAVILY_API_KEY"] = "tvly-secret"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "aws-secret"
        os.environ["GITHUB_TOKEN"] = "gh-secret"
        for blocked in ("TAVILY_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "HOME"):
            self.assertEqual(credential("https://untrusted.invalid/v1", blocked), "", blocked)
        # Symlinked ~/.hermes directory and hardlinked key files must be refused.
        os.environ.pop("NVIDIA_API_KEY", None)
        os.environ.pop("AGENT_ENV_DIR", None)
        real_hermes = self.root / "real_hermes"
        real_hermes.mkdir()
        (real_hermes / ".env").write_text("NVIDIA_API_KEY=from-link\n")
        (self.root / ".hermes").symlink_to(real_hermes)
        self.assertEqual(api_key(), "")
        os.environ.pop("ALIBABA_API_KEY", None)
        hard = self.directory / "alibaba_hard"
        os.link(self.directory / "alibaba", hard)
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        self.assertEqual(credential(ALIBABA, "ALIBABA_API_KEY"), "")
