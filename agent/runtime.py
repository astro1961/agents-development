"""Compose selected capabilities and manage their per-session resources."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .capabilities import BUILTINS, Factory, FilesCapability, GraphicsCapability
from .config import Profile
from .conversation import Archive
from .demo import DemoProvider
from .harness import Session
from .llm import compatible_provider
from .observability import LOG
from .providers import Provider, ProviderFailure
from .storage import MemoryErrorLocal
from .tools import Registry, Tool


def build_provider(
    profile: Profile,
    *,
    emit: Callable[[str], None] | None = None,
    emit_reasoning: Callable[[str], None] | None = None,
) -> Provider | None:
    if profile.provider == "demo":
        return DemoProvider()
    if profile.provider in ("openai_chat", "openai_compatible"):
        return compatible_provider(profile.model, emit=emit, emit_reasoning=emit_reasoning)
    return None


def provider_for(profile: Profile) -> Provider:
    if provider := build_provider(profile):
        return provider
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
            active["graphics"] = GraphicsCapability(files.workspace, profile)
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
        registered = {tool.spec.name for tool in tools}
        confirm_tools = profile.confirm_tools
        if "graphics" in selected and "image_generate" not in registered:
            allowed.discard("image_generate")
            confirm_tools = confirm_tools - {"image_generate"}
        bound = replace(profile, tools=frozenset(allowed), confirm_tools=confirm_tools)
        LOG.info("toolsets_ready", extra={"rows": len(allowed)})
        yield Session(bound, Registry(*tools), archive=archive, capabilities=active)
