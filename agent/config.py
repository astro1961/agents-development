"""Load and validate one profile. A missing permission never grants access."""

import hashlib
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).with_name("default.toml")


@dataclass(frozen=True)
class Limits:
    max_steps: int = 4
    max_tool_calls: int = 2
    timeout_seconds: int = 15
    max_result_chars: int = 4000
    history_turns: int = 4
    history_chars: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            minimum = 0 if field.name in {"max_tool_calls", "history_turns", "history_chars"} else 1
            if type(value) is not int or value < minimum:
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


def _profile_id(path: Path) -> str:
    resolved = path.resolve()
    slug = re.sub("[^a-zA-Z0-9_-]", "_", resolved.stem)[:60]
    if resolved.parent == DEFAULT_PROFILE.parent.resolve():
        return slug
    digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
    return f"{slug}-{digest}"


def load_profile(path: Path = DEFAULT_PROFILE) -> Profile:
    with path.open("rb") as file:
        data = tomllib.load(file)
    provider = data.get("provider", "demo")
    instructions = data.get("instructions")
    names = data.get("tools")
    groups = data.get("toolsets", [])
    sessions = data.get("sessions", False)
    limits = data.get("limits", {})
    if (
        data.keys() - {"instructions", "tools", "limits", "provider", "toolsets", "sessions"}
        or type(sessions) is not bool
        or not isinstance(groups, list)
        or any(not isinstance(g, str) or not g for g in groups)
        or len(set(groups)) != len(groups)
        or provider not in ("demo", "nvidia")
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
    )
