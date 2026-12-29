"""Read one named credential for a known cloud endpoint without sourcing an env file."""

import os
import re
import shlex
import stat
from pathlib import Path

from .observability import LOG

NVIDIA = "https://integrate.api.nvidia.com/v1"
ALIBABA = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
CLOUDFLARE = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"
HIRIFY = "https://api.hirify.me"
_FILES = {
    (HIRIFY, "HIRIFY_AGENT_KEY"): "hirify",
    (GEMINI, "GOOGLE_API_KEY"): "geminiapikey-*",
    (NVIDIA, "NVIDIA_API_KEY"): "llm/providers.env",
    (ALIBABA, "ALIBABA_API_KEY"): "alibaba",
    (CLOUDFLARE, "CLOUDFLARE_API_TOKEN"): "cloudflare-workers",
    (CLOUDFLARE, "CLOUDFLARE_ACCOUNT_ID"): "cloudflare-workers",
}
_RESERVED = {
    **{name: url for url, name in _FILES},
    "TAVILY_API_KEY": "",
}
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
    owner = _RESERVED.get(name)
    if owner is not None and base_url != owner:
        return ""
    if owner is None and (
        name.upper() in _BLOCKED_EXACT or name.upper().startswith(_BLOCKED_PREFIXES)
    ):
        return ""
    if value := os.environ.get(name, "").strip():
        return value
    directory = os.environ.get("AGENT_ENV_DIR")
    relative = _FILES.get((base_url, name))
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
