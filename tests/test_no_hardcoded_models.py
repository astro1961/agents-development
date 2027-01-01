"""Guard: model names, provider URLs, hosts, and key envs live only in models.toml."""

import re
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from agent.config import load_registry

AGENT_ROOT = Path(__file__).resolve().parent.parent / "agent"
_MODEL_FAMILY_PATTERNS = (
    re.compile(r"(?i)gemini-"),
    re.compile(r"(?i)\bqwen"),
    re.compile(r"(?i)\bllama"),
    re.compile(r"(?i)\bflux"),
    re.compile(r"(?i)\bnemotron"),
    re.compile(r"(?i)\bgpt-"),
)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _registry_literals() -> set[str]:
    registry = load_registry()
    literals: set[str] = set()
    for provider in registry.providers.values():
        if provider.base_url:
            literals.add(provider.base_url)
            host = urlsplit(provider.base_url).hostname
            if host and host not in _LOCAL_HOSTS:
                literals.add(host)
        if provider.api_key_env:
            literals.add(provider.api_key_env)
        if provider.account_id_env:
            literals.add(provider.account_id_env)
    for preset in registry.models.values():
        if preset.provider != "demo":
            literals.add(preset.model.name)
    for img in registry.image_models.values():
        literals.add(img.name)
    return literals


class NoHardcodedModelsTests(unittest.TestCase):
    def test_no_registry_literals_or_model_families_in_agent_python(self) -> None:
        literals = sorted(_registry_literals())
        self.assertGreater(len(literals), 10)
        violations: list[str] = []
        for py_file in sorted(AGENT_ROOT.rglob("*.py")):
            rel = py_file.relative_to(AGENT_ROOT.parent)
            text = py_file.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for lit in literals:
                    if lit in line:
                        violations.append(f"{rel}:{lineno}: registry literal {lit!r}")
                for pattern in _MODEL_FAMILY_PATTERNS:
                    if match := pattern.search(line):
                        violations.append(
                            f"{rel}:{lineno}: model family pattern {match.group(0)!r}"
                        )
        self.assertEqual(
            violations, [], "Hardcoded models/providers found:\n" + "\n".join(violations)
        )
