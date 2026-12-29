"""Local agent engine with pluggable providers and tools."""

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _package_version() -> str:
    try:
        return version("agents-development")
    except PackageNotFoundError:
        # A source checkout can run without a distribution installed.
        try:
            path = Path(__file__).resolve().parents[1] / "pyproject.toml"
            project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
            if project["name"] == "agents-development":
                return str(project["version"])
        except (OSError, KeyError, TypeError, ValueError):
            pass
        return "версия неизвестна"


__version__ = _package_version()
