"""Compose selected capabilities and manage their per-session resources."""

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .capabilities import BUILTINS, Factory, FilesCapability, GraphicsCapability
from .config import Profile, load_registry
from .conversation import Archive
from .credentials import credential
from .demo import DemoProvider
from .harness import Session
from .llm import NVIDIAProvider, compatible_provider
from .observability import LOG
from .providers import Provider, ProviderFailure
from .storage import MemoryErrorLocal
from .tools import Registry, Tool


def provider_for(profile: Profile) -> Provider:
    if profile.provider == "demo":
        return DemoProvider()
    if profile.provider == "nvidia":
        prov = load_registry().providers["nvidia"]
        if (
            prov.base_url
            and prov.api_key_env
            and (key := credential(prov.base_url, prov.api_key_env))
        ):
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
    capabilities: Mapping[str, Factory] | None = None,
) -> Iterator[Session]:
    selected = set(profile.toolsets)
    extra = capabilities or {}
    groups = BUILTINS.keys() | {"graphics"}
    if extra.keys() & groups or selected - groups - extra.keys():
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
        if "graphics" in selected:
            files = active.get("files")
            if not isinstance(files, FilesCapability):
                raise ValueError("graphics requires files")
            active["graphics"] = GraphicsCapability(files.workspace)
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
        bound = replace(profile, tools=frozenset(allowed))
        LOG.info("toolsets_ready", extra={"rows": len(allowed)})
        yield Session(bound, Registry(*tools), archive=archive, capabilities=active)
