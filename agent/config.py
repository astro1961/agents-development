"""Load and validate one profile. A missing permission never grants access."""

import hashlib
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import SplitResult, urlsplit

from .storage import read_md

DEFAULT_PROFILE = Path(__file__).with_name("default.toml")
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


def endpoint(base_url: str) -> SplitResult:
    if (
        not isinstance(base_url, str)
        or not base_url.isascii()
        or not base_url.isprintable()
        or re.search(r"[\s\\?#]", base_url)
    ):
        raise ValueError("base_url")
    url = urlsplit(base_url)
    if (
        not url.hostname
        or url.username is not None
        or url.port == 0
        or url.scheme not in ("http", "https")
        or (url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"))
    ):
        raise ValueError("base_url")
    return url


@dataclass(frozen=True)
class Model:
    name: str = DEFAULT_MODEL
    max_tokens: int = 2048
    temperature: float | None = None
    thinking: str | bool | None = None
    final_thinking: str | bool | None = None
    base_url: str | None = None
    api_key_env: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not self.name.isprintable():
            raise ValueError("name")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 200_000:
            raise ValueError("max_tokens")
        if self.temperature is not None and (
            type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature")
        for level in (self.thinking, self.final_thinking):
            if (
                level is not None
                and type(level) is not bool
                and level not in ("auto", "off", "low", "medium", "high")
            ):
                raise ValueError("thinking")
        if self.base_url is not None:
            endpoint(self.base_url)
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str)
            or not re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", self.api_key_env)
        ):
            raise ValueError("api_key_env")


_LIMIT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_steps": (1, 100),
    "max_tool_calls": (0, 100),
    "timeout_seconds": (1, 3600),
    "max_result_chars": (1, 500_000),
    "history_turns": (0, 100),
    "history_chars": (0, 500_000),
    "argument_retries": (0, 10),
    "context_chars": (1, 2_000_000),
    "learning_steps": (1, 100),
    "max_total_tokens": (0, 10_000_000),
}


@dataclass(frozen=True)
class Limits:
    max_steps: int = 4
    max_tool_calls: int = 2
    timeout_seconds: int = 15
    max_result_chars: int = 4000
    history_turns: int = 4
    history_chars: int = 0
    argument_retries: int = 0
    context_chars: int = 64000
    learning_steps: int = 3
    max_total_tokens: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            minimum, maximum = _LIMIT_BOUNDS[field.name]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(field.name)
        if 0 < self.history_chars < 512:
            raise ValueError("history_chars")


@dataclass(frozen=True)
class Profile:
    instructions: str
    tools: frozenset[str]
    limits: Limits
    provider: str = "demo"
    toolsets: tuple[str, ...] = ()
    profile_id: str = "default"
    sessions: bool = False
    model: Model = Model()
    confirm_tools: frozenset[str] = frozenset()
    bundle: Path | None = None
    workspace: Path | None = None

    def folder(self, name: str) -> Path | None:
        if not self.bundle:
            return None
        folder = self.bundle / name
        if self.bundle.is_symlink() or folder.is_symlink():
            raise ValueError("Invalid bundle folder")
        return folder if folder.is_dir() else None


def _profile_id(path: Path) -> str:
    resolved = path.resolve()
    slug = re.sub("[^a-zA-Z0-9_-]", "_", resolved.stem)[:60]
    if resolved.parent == DEFAULT_PROFILE.parent.resolve():
        return slug
    digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
    return f"{slug}-{digest}"


def load_profile(path: Path = DEFAULT_PROFILE) -> Profile:
    bundle = path if path.is_dir() else None
    if bundle:
        if bundle.is_symlink():
            raise ValueError("Invalid bundle")
        bundle = bundle.resolve()
        data = tomllib.loads(read_md(bundle / "harness.toml", 32000))
        system = read_md(bundle / "system.md", 16000).strip()
        if not system or "instructions" in data:
            raise ValueError("Expected system.md as the single instruction source")
        rules = read_md(bundle / "guardrails.md", 8000).strip()
        data["instructions"] = (system + "\n\n" + rules).strip()
    else:
        raw = read_md(path, 32000)
        if not raw:
            raise ValueError("Invalid profile")
        data = tomllib.loads(raw)
    provider = data.get("provider", "demo")
    instructions = data.get("instructions")
    names = data.get("tools")
    groups = data.get("toolsets", [])
    confirm = data.get("confirm_tools", [])
    sessions = data.get("sessions", False)
    limits = data.get("limits", {})
    model = data.get("model", {})
    if (
        data.keys()
        - {
            "instructions",
            "tools",
            "limits",
            "provider",
            "toolsets",
            "sessions",
            "model",
            "confirm_tools",
        }
        or not isinstance(confirm, list)
        or any(not isinstance(t, str) or not t for t in confirm)
        or len(set(confirm)) != len(confirm)
        or not isinstance(model, dict)
        or model.keys() - {field.name for field in fields(Model)}
        or type(sessions) is not bool
        or not isinstance(groups, list)
        or any(not isinstance(g, str) or not g for g in groups)
        or len(set(groups)) != len(groups)
        or provider not in ("demo", "nvidia", "openai_compatible")
        or (provider == "openai_compatible" and not {"base_url", "name"} <= model.keys())
        or (provider != "openai_compatible" and {"base_url", "api_key_env"} & model.keys())
        or not isinstance(instructions, str)
        or not instructions.strip()
        or not isinstance(names, list)
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
        or not isinstance(limits, dict)
        or limits.keys() - {field.name for field in fields(Limits)}
    ):
        raise ValueError("Invalid profile")
    return Profile(
        instructions,
        frozenset(names),
        Limits(**limits),
        provider,
        tuple(groups),
        _profile_id(path),
        sessions,
        Model(**model),
        frozenset(confirm),
        bundle,
    )
