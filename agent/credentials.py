"""Read one named credential for a known cloud endpoint without sourcing an env file."""

import os
import re
import shlex
import stat
from functools import lru_cache
from pathlib import Path

from . import config
from .observability import LOG

_BLOCKED_PREFIXES = (
    "AGENT_",
    "TAVILY_",
    "AWS_",
    "GITHUB_",
    "GH_",
    "SSH_",
    "XDG_",
    "SSL_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "REQUESTS_",
    "PYTHON",
)
_BLOCKED_EXACT = frozenset({"HOME", "PATH", "USER", "LOGNAME", "SHELL", "PWD", "LANG", "LC_ALL"})
_MAX_ENV_FILE = 131072


def normalize_url(base_url: str) -> str:
    """Return canonical scheme://host[:port]/path without trailing slash, or '' if invalid."""
    try:
        url = config.endpoint(base_url)
    except ValueError:
        return ""
    scheme = url.scheme.lower()
    host = (url.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = url.port
    default_port = 443 if scheme == "https" else 80
    netloc = host if port is None or port == default_port else f"{host}:{port}"
    path = url.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


@lru_cache(maxsize=8)
def _load_bindings(
    path: Path, mtime_ns: int, size: int
) -> tuple[dict[tuple[str, str], str], dict[str, frozenset[str]]]:
    del mtime_ns, size
    registry = config.load_registry(path)
    files: dict[tuple[str, str], str] = {}
    reserved_mut: dict[str, set[str]] = {"TAVILY_API_KEY": set()}
    for provider in registry.providers.values():
        if not provider.base_url:
            continue
        norm = normalize_url(provider.base_url)
        if not norm:
            continue
        for env_name in (provider.api_key_env, provider.account_id_env):
            if not env_name:
                continue
            reserved_mut.setdefault(env_name, set()).add(norm)
            if provider.key_file:
                files[(norm, env_name)] = provider.key_file
    reserved = {name: frozenset(urls) for name, urls in reserved_mut.items()}
    return files, reserved


def _registry_bindings() -> tuple[dict[tuple[str, str], str], dict[str, frozenset[str]]]:
    path = config.MODELS_FILE
    info = path.stat()
    return _load_bindings(path, info.st_mtime_ns, info.st_size)


def _parse_value(fd: int, name: str) -> str:
    with os.fdopen(fd, encoding="utf-8") as file:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_ENV_FILE:
            return ""
        text = file.read(_MAX_ENV_FILE + 1)
        if len(text) > _MAX_ENV_FILE:
            return ""
        for line in text.splitlines():
            match = re.match(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.*)$", line)
            if match:
                values = shlex.split(match[1], comments=True)
                return values[0] if len(values) == 1 else ""
    return ""


def _open_under(root: Path, parts: tuple[str, ...]) -> int:
    dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for segment in parts[:-1]:
            next_fd = os.open(segment, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def file_value(path: Path, name: str) -> str:
    try:
        fd = _open_under(path.parent, (path.name,))
        return _parse_value(fd, name)
    except (OSError, ValueError):
        LOG.warning("key_file_unavailable")
    return ""


def credential(base_url: str, name: str) -> str:
    files, reserved = _registry_bindings()
    norm = normalize_url(base_url)
    allowed_urls = reserved.get(name)
    if allowed_urls is not None:
        if not norm or norm not in allowed_urls:
            return ""
    elif (
        name.upper() in _BLOCKED_EXACT
        or name.upper().startswith(_BLOCKED_PREFIXES)
        or name.upper().endswith("_AGENT_KEY")
    ):
        return ""
    if value := os.environ.get(name, "").strip():
        return value
    directory = os.environ.get("AGENT_ENV_DIR")
    relative = files.get((norm, name))
    if not directory or not relative:
        return ""
    root = Path(directory)
    if not root.is_absolute():
        return ""
    if relative.endswith("*"):
        try:
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                candidates = sorted(
                    n for n in os.listdir(directory_fd) if n.startswith(relative[:-1])
                )
            finally:
                os.close(directory_fd)
        except OSError:
            LOG.warning("key_file_unavailable")
            return ""
    else:
        candidates = [relative]
    for candidate in candidates:
        try:
            fd = _open_under(root, Path(candidate).parts)
            if value := _parse_value(fd, name).strip():
                return value
        except (OSError, ValueError):
            LOG.warning("key_file_unavailable")
    return ""
