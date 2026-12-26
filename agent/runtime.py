"""Compose only selected toolsets and manage their per-session resources."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .config import Profile
from .conversation import Archive
from .demo import basic_tools
from .harness import Session
from .hooks import Hook
from .marketplace.tools import REPORTS, sample_tools
from .memory import Memory, MemoryErrorLocal
from .observability import LOG
from .skills import Skills
from .tools import Registry, Tool
from .web import Web


@contextmanager
def open_session(
    profile: Profile, *, chat: bool = False, hooks: Sequence[Hook] = ()
) -> Iterator[Session]:
    with ExitStack() as stack:
        web = Web(profile.limits.max_result_chars) if "web" in profile.toolsets else None
        try:
            memory = Memory(profile.profile_id) if "memory" in profile.toolsets else None
            archive = Archive(profile.profile_id) if chat and profile.sessions else None
            skills = Skills(profile.profile_id) if "skills" in profile.toolsets else None
        except (OSError, UnicodeError) as exc:
            raise MemoryErrorLocal("Ошибка загрузки памяти") from exc
        # Factories stay local to a session: an integration can own a context manager.
        catalog: dict[str, Callable[[], tuple[Tool, ...]]] = {
            "basic": basic_tools,
            "marketplace": lambda: stack.enter_context(sample_tools()),
        }
        if web:
            catalog["web"] = web.tools
        if memory:
            catalog["memory"] = memory.tools
        if skills:
            catalog["skills"] = skills.tools
        selected = set(profile.toolsets)
        if selected - catalog.keys():
            raise ValueError("Unknown toolset")
        # Older profiles list individual tools, with no implicit grant to the group.
        enabled = selected | {"basic"}
        if profile.tools.intersection(REPORTS):
            enabled.add("marketplace")
        allowed = set(profile.tools)
        tools: list[Tool] = []
        for name, factory in catalog.items():
            if name in enabled:
                group = factory()
                tools.extend(group)
                if name in selected:
                    allowed.update(tool.spec.name for tool in group)
        bound = replace(profile, tools=frozenset(allowed))
        LOG.info("toolsets_ready", extra={"rows": len(allowed)})
        yield Session(
            bound,
            Registry(*tools),
            web=web,
            memory=memory,
            archive=archive,
            skills=skills,
            hooks=hooks,
        )
