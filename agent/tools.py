"""Only explicitly registered, permitted tools can run."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: tuple[str, ...]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, str]
    call_id: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    execute: Callable[[Mapping[str, str], float], str]


class InvalidArguments(ValueError):
    """A tool rejected its input before performing an action."""


class RejectedArguments(InvalidArguments):
    """Input crossed a trust boundary. Do not send it back for correction."""


class Registry:
    def __init__(self, *tools: Tool) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.spec.name in self._tools:
                raise ValueError("Duplicate tool")
            self._tools[tool.spec.name] = tool

    def allowed(self, names: frozenset[str]) -> tuple[ToolSpec, ...]:
        if names - self._tools.keys():
            raise ValueError("Unknown tool in profile")
        return tuple(tool.spec for name, tool in self._tools.items() if name in names)

    def authorize(self, name: str, allowed: frozenset[str]) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise LookupError
        if name not in allowed:
            raise PermissionError
        return tool

    def resolve(self, call: ToolCall, allowed: frozenset[str]) -> Tool:
        tool = self.authorize(call.name, allowed)
        args = call.arguments
        if (
            not isinstance(args, Mapping)
            or args.keys() != set(tool.spec.parameters)
            or any(not isinstance(value, str) or not value.strip() for value in args.values())
        ):
            raise InvalidArguments
        return tool


class ToolFailure(Exception):
    """A public error code, without arguments or subprocess output."""

    def __init__(self, status: str) -> None:
        self.status = status
