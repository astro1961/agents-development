"""Compose only selected capabilities and manage their per-session resources."""

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .capabilities import BUILTINS, Factory
from .config import Profile
from .conversation import Archive
from .credentials import NVIDIA, credential
from .demo import DemoProvider
from .external import external_hooks
from .harness import Session
from .hooks import Hook
from .nvidia import NVIDIAProvider, compatible_provider
from .observability import LOG
from .providers import Provider, ProviderFailure
from .storage import MemoryErrorLocal, read_md
from .tools import Registry, Tool


def provider_for(profile: Profile) -> Provider:
    if profile.provider == "demo":
        return DemoProvider()
    if profile.provider == "nvidia":
        if key := credential(NVIDIA, "NVIDIA_API_KEY"):
            return NVIDIAProvider(key)
    elif profile.provider == "openai_compatible":
        if remote := compatible_provider(profile.model):
            return remote
    raise ProviderFailure("missing_key")


@contextmanager
def open_session(
    profile: Profile,
    *,
    chat: bool = False,
    hooks: Sequence[Hook] = (),
    capabilities: Mapping[str, Factory] | None = None,
) -> Iterator[Session]:
    selected = set(profile.toolsets)
    extra = capabilities or {}
    if extra.keys() & BUILTINS.keys() or selected - BUILTINS.keys() - extra.keys():
        raise ValueError("Unknown or duplicate capability")
    enabled = selected | {"basic"}
    with ExitStack() as stack:
        try:
            archive = Archive(profile.profile_id) if chat and profile.sessions else None
            active = {
                name: factory(profile, stack)
                for name, factory in {**BUILTINS, **extra}.items()
                if name in enabled
            }
        except (OSError, UnicodeError) as exc:
            raise MemoryErrorLocal("Ошибка загрузки профиля") from exc
        allowed = set(profile.tools)
        tools: list[Tool] = []
        commands: set[str] = set()
        for name, cap in active.items():
            if commands.intersection(cap.commands):
                raise ValueError("Duplicate capability command")
            commands.update(cap.commands)
            group = cap.tools()
            tools.extend(group)
            if name in selected:
                allowed.update(tool.spec.name for tool in group)
        try:
            if guidance := profile.folder("tool_guidance"):
                for index, tool in enumerate(tools):
                    spec = tool.spec
                    if spec.name not in allowed or not re.fullmatch(r"[a-zA-Z0-9_-]+", spec.name):
                        continue
                    if note := read_md(guidance / (spec.name + ".md"), 2000).strip():
                        described = replace(spec, description=spec.description + "\n" + note)
                        tools[index] = replace(tool, spec=described)
            bound = replace(profile, tools=frozenset(allowed))
            ext = external_hooks(bound)
        except (OSError, UnicodeError) as exc:
            raise MemoryErrorLocal("Ошибка загрузки профиля") from exc
        LOG.info("toolsets_ready", extra={"rows": len(allowed)})
        yield Session(
            bound,
            Registry(*tools),
            archive=archive,
            capabilities=active,
            hooks=(*ext, *hooks),
        )
