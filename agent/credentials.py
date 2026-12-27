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
_FILES = {
    (NVIDIA, "NVIDIA_API_KEY"): "llm/providers.env",
    (ALIBABA, "ALIBABA_API_KEY"): "alibaba",
    (CLOUDFLARE, "CLOUDFLARE_API_TOKEN"): "cloudflare-workers",
    (CLOUDFLARE, "CLOUDFLARE_ACCOUNT_ID"): "cloudflare-workers",
}
_RESERVED = {name: url for url, name in _FILES}


def file_value(path: Path, name: str) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as file:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 131072:
                return ""
            for line in file:
                match = re.match(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.*)$", line)
                if match:
                    values = shlex.split(match[1], comments=True)
                    return values[0] if len(values) == 1 else ""
    except (OSError, ValueError):
        LOG.warning("key_file_unavailable")
    return ""


def credential(base_url: str, name: str) -> str:
    owner = _RESERVED.get(name)
    if owner is not None and base_url != owner:
        return ""
    if value := os.environ.get(name, "").strip():
        return value
    directory = os.environ.get("AGENT_ENV_DIR")
    relative = _FILES.get((base_url, name))
    if not directory or not relative:
        return ""
    root = Path(directory)
    path = root / relative
    if not root.is_absolute() or root.is_symlink() or path.parent.is_symlink():
        return ""
    return file_value(path, name)
