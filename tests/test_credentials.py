import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import load_models, load_profile, load_registry
from agent.credentials import credential
from agent.llm import compatible_provider
from agent.providers import ProviderFailure
from agent.runtime import build_provider, provider_for
from agent.storage import has_secret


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
        self.assertIn("local", load_models())
        providers = load_registry().providers
        self.nvidia_url = providers["nvidia"].base_url or ""
        self.alibaba_url = providers["alibaba"].base_url or ""
        self.cloudflare_url = providers["cloudflare"].base_url or ""
        self.gemini_url = providers["gemini"].base_url or ""
        self.profiles = [load_profile(model=name) for name in ("nvidia", "alibaba", "cloudflare")]

    def test_service_agent_keys_are_private(self) -> None:
        os.environ["SERVICE_AGENT_KEY"] = "fixture"
        self.assertFalse(credential("https://example.org", "SERVICE_AGENT_KEY"))
        self.assertTrue(has_secret("SERVICE_AGENT_KEY=fixture"))

    def test_opt_in_and_no_process_export(self) -> None:
        for profile in self.profiles:
            with self.assertRaises(ProviderFailure):
                provider_for(profile)
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        before = dict(os.environ)
        for profile in self.profiles:
            self.assertIsNotNone(provider_for(profile))
        self.assertEqual(credential(self.nvidia_url, "NVIDIA_API_KEY"), "example-nv")
        self.assertEqual(credential(self.alibaba_url, "ALIBABA_API_KEY"), "example-ali")
        self.assertEqual(credential(self.cloudflare_url, "CLOUDFLARE_API_TOKEN"), "example-cf")
        self.assertEqual(dict(os.environ), before)
        os.environ["NVIDIA_API_KEY"] = "override"
        self.assertEqual(credential(self.nvidia_url, "NVIDIA_API_KEY"), "override")

    def test_no_file_credential_for_arbitrary_endpoint_or_variable(self) -> None:
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        for url in (
            "https://api.example.org/v1",
            self.alibaba_url + "/other",
            self.nvidia_url,
            self.cloudflare_url,
        ):
            model = replace(self.profiles[1].model, base_url=url)
            self.assertIsNone(compatible_provider(model))
        self.assertEqual(credential(self.alibaba_url, "IGNORED"), "")
        alternate = self.root / "alternate"
        alternate.mkdir()
        (alternate / "alibaba").symlink_to(self.directory / "alibaba")
        os.environ["AGENT_ENV_DIR"] = str(alternate)
        self.assertEqual(credential(self.alibaba_url, "ALIBABA_API_KEY"), "")
        (self.root / ".hermes").mkdir()
        (self.root / ".hermes/.env").write_text("NVIDIA_API_KEY=other-account")
        self.assertIsNone(build_provider(self.profiles[0]))

    def test_gemini_key_selection_and_official_endpoint_only(self) -> None:
        profile = load_profile(model="gemini")
        self.assertEqual(profile.model.base_url, self.gemini_url)
        self.assertEqual(profile.model.api_key_env, "GOOGLE_API_KEY")
        self.assertEqual(profile.model.name, "gemini-3.1-flash-lite")
        self.assertIsNone(compatible_provider(profile.model))
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        (self.directory / "unrelated").write_text("GOOGLE_API_KEY=unrelated")
        (self.directory / "geminiapikey-0").symlink_to(self.directory / "unrelated")
        (self.directory / "geminiapikey-1").write_text("GOOGLE_API_KEY='unterminated")
        self.assertIsNone(compatible_provider(profile.model))
        (self.directory / "geminiapikey-b").write_text("GOOGLE_API_KEY=second")
        (self.directory / "geminiapikey-a").write_text("export GOOGLE_API_KEY='first' # comment")
        self.assertEqual(credential(self.gemini_url, "GOOGLE_API_KEY"), "first")
        self.assertIsNotNone(compatible_provider(profile.model))
        self.assertNotIn("GOOGLE_API_KEY", os.environ)
        self.assertEqual(credential(self.alibaba_url, "GOOGLE_API_KEY"), "")
        os.environ["GOOGLE_API_KEY"] = "override"
        self.assertEqual(credential(self.gemini_url, "GOOGLE_API_KEY"), "override")
        self.assertEqual(credential(self.gemini_url + "/other", "GOOGLE_API_KEY"), "")
        self.assertEqual(credential("https://example.org/v1", "GOOGLE_API_KEY"), "")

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
        # ~/.hermes/.env is never read, and hardlinked key files must be refused.
        os.environ.pop("NVIDIA_API_KEY", None)
        os.environ.pop("AGENT_ENV_DIR", None)
        real_hermes = self.root / "real_hermes"
        real_hermes.mkdir()
        (real_hermes / ".env").write_text("NVIDIA_API_KEY=from-link\n")
        (self.root / ".hermes").symlink_to(real_hermes)
        self.assertIsNone(build_provider(self.profiles[0]))
        os.environ.pop("ALIBABA_API_KEY", None)
        hard = self.directory / "alibaba_hard"
        os.link(self.directory / "alibaba", hard)
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        self.assertEqual(credential(self.alibaba_url, "ALIBABA_API_KEY"), "")

    def test_registry_driven_credentials_url_normalization_and_new_provider(self) -> None:
        import agent.config as cfg
        import agent.credentials as creds

        for legacy in ("NVIDIA", "ALIBABA", "CLOUDFLARE", "GEMINI", "_FILES"):
            self.assertFalse(hasattr(creds, legacy), legacy)

        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        # Normalized URL (uppercase host, default port, trailing slash) matches built-in binding.
        self.assertEqual(
            credential("HTTPS://Integrate.API.Nvidia.com:443/v1/", "NVIDIA_API_KEY"),
            "example-nv",
        )
        self.assertEqual(
            credential("https://integrate.api.nvidia.com/v1/extra", "NVIDIA_API_KEY"), ""
        )

        # Adding a brand-new provider to models.toml binds its key and reads from AGENT_ENV_DIR.
        custom_models = self.root / "models.toml"
        custom_models.write_text(
            """
[defaults]
chat_model = "acme"
image_model = "acme_img"

[providers.acme]
base_url = "https://api.acme.example/v1/"
api_key_env = "ACME_API_KEY"
key_file = "acme.env"
protocol = "openai_chat"

[models.acme]
provider = "acme"
name = "acme-chat"

[image_models.acme_img]
provider = "acme"
protocol = "cloudflare_run"
name = "acme-img"
free = true
aspect_ratios = ["1:1"]
""",
            encoding="utf-8",
        )
        (self.directory / "acme.env").write_text("ACME_API_KEY=acme-from-file\n")
        with patch.object(cfg, "MODELS_FILE", custom_models):
            self.assertEqual(
                credential("https://api.acme.example/v1", "ACME_API_KEY"), "acme-from-file"
            )
            self.assertEqual(credential("https://other.example/v1", "ACME_API_KEY"), "")
            os.environ["ACME_API_KEY"] = "acme-env"
            self.assertEqual(credential("https://other.example/v1", "ACME_API_KEY"), "")
            self.assertEqual(
                credential("HTTPS://API.ACME.EXAMPLE:443/v1/", "ACME_API_KEY"), "acme-env"
            )
            os.environ["TAVILY_API_KEY"] = "tvly-secret"
            self.assertEqual(credential("https://api.acme.example/v1", "TAVILY_API_KEY"), "")

    def test_subdirectory_wildcard_key_file_and_symlink_rejection(self) -> None:
        import agent.config as cfg

        custom_models = self.root / "models_nested.toml"
        custom_models.write_text(
            """
[defaults]
chat_model = "acme"
image_model = "acme_img"

[providers.acme]
base_url = "https://api.acme.example/v1"
api_key_env = "ACME_API_KEY"
key_file = "nested/acme-*"
protocol = "openai_chat"

[models.acme]
provider = "acme"
name = "acme-chat"

[image_models.acme_img]
provider = "acme"
protocol = "cloudflare_run"
name = "acme-img"
free = true
aspect_ratios = ["1:1"]
""",
            encoding="utf-8",
        )
        nested = self.directory / "nested"
        nested.mkdir()
        (nested / "acme-2").write_text("ACME_API_KEY=second\n")
        (nested / "acme-1").write_text("ACME_API_KEY=first\n")
        os.environ["AGENT_ENV_DIR"] = str(self.directory)
        with patch.object(cfg, "MODELS_FILE", custom_models):
            self.assertEqual(credential("https://api.acme.example/v1", "ACME_API_KEY"), "first")
            # Symlinked subdirectory must be refused via O_NOFOLLOW.
            alt = self.root / "alt_env"
            alt.mkdir()
            (alt / "nested").symlink_to(nested)
            os.environ["AGENT_ENV_DIR"] = str(alt)
            self.assertEqual(credential("https://api.acme.example/v1", "ACME_API_KEY"), "")
