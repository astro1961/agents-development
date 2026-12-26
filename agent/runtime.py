"""Compose one session and close its resources on exit."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from .config import Profile
from .demo import demo_registry
from .harness import Session
from .marketplace.tools import REPORTS, sample_tools


@contextmanager
def open_session(profile: Profile) -> Iterator[Session]:
    with ExitStack() as stack:
        extra = stack.enter_context(sample_tools()) if profile.tools.intersection(REPORTS) else ()
        yield Session(profile, demo_registry(*extra))
