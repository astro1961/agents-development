"""Only explicitly registered, permitted tools can run."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

Value = str | int | bool
Arguments = Mapping[str, Value]


def text_arg(args: Arguments, name: str, default: str = "") -> str:
    value = args.get(name, default)
    if not isinstance(value, str):
        raise InvalidArguments
    return value


@dataclass(frozen=True)
class Parameter:
    kind: Literal["str", "int", "bool", "enum"] = "str"
    description: str = ""
    required: bool = True
    choices: tuple[str, ...] = ()
    allow_empty: bool = False

    def __post_init__(self) -> None:
        if (
            self.kind not in ("str", "int", "bool", "enum")
            or type(self.required) is not bool
            or type(self.allow_empty) is not bool
            or (self.allow_empty and self.kind != "str")
            or not isinstance(self.description, str)
            or (self.kind == "enum") != bool(self.choices)
            or not isinstance(self.choices, tuple)
            or any(not isinstance(v, str) or not v.strip() for v in self.choices)
            or len(set(self.choices)) != len(self.choices)
        ):
            raise ValueError("Invalid parameter")

    def accepts(self, value: Value) -> bool:
        if self.kind == "int":
            return type(value) is int
        if self.kind == "bool":
            return type(value) is bool
        if not isinstance(value, str):
            return False
        if self.allow_empty:
            return True
        return bool(value.strip()) and (not self.choices or value in self.choices)

    def schema(self) -> dict[str, object]:
        kinds = {"str": "string", "enum": "string", "int": "integer", "bool": "boolean"}
        data: dict[str, object] = {"type": kinds[self.kind]}
        if self.description:
            data["description"] = self.description
        if self.choices:
            data["enum"] = list(self.choices)
        return data


@dataclass(frozen=True, init=False)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Parameter]
    mutating: bool
    reads_private: bool
    sends_external: bool
    untrusted_output: bool
    domain: str

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Parameter] | tuple[str, ...],
        *,
        mutating: bool = False,
        reads_private: bool = False,
        sends_external: bool = False,
        untrusted_output: bool = False,
        domain: str = "",
    ) -> None:
        # A tuple of names remains shorthand for required strings.
        fields = (
            dict.fromkeys(parameters, Parameter())
            if isinstance(parameters, tuple)
            else dict(parameters)
        )
        if (
            len(fields) != len(parameters)
            or any(
                type(flag) is not bool
                for flag in (mutating, reads_private, sends_external, untrusted_output)
            )
            or not isinstance(domain, str)
            or any(
                not isinstance(k, str) or not k.strip() or not isinstance(p, Parameter)
                for k, p in fields.items()
            )
        ):
            raise ValueError("Invalid tool schema")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "parameters", MappingProxyType(fields))
        object.__setattr__(self, "mutating", mutating)
        object.__setattr__(self, "reads_private", reads_private)
        object.__setattr__(self, "sends_external", sends_external)
        object.__setattr__(self, "untrusted_output", untrusted_output)
        object.__setattr__(self, "domain", domain)

    def schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {k: p.schema() for k, p in self.parameters.items()},
            "required": [k for k, p in self.parameters.items() if p.required],
            "additionalProperties": False,
        }


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Arguments
    call_id: str | None = field(default=None, compare=False)


def canonical_call(call: ToolCall) -> tuple[str, tuple[tuple[str, Value], ...]]:
    """Normalize string whitespace and argument ordering for duplicate-call guards."""
    items = sorted((k, v.strip() if isinstance(v, str) else v) for k, v in call.arguments.items())
    return (call.name, tuple(items))


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    execute: Callable[[Arguments, float], str]


class ActionError(str):
    """Recoverable tool-level action failure; recorded with Observation.error=True."""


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
            or args.keys() - tool.spec.parameters.keys()
            or any(
                not field.accepts(args[key]) if key in args else field.required
                for key, field in tool.spec.parameters.items()
            )
        ):
            raise InvalidArguments
        return tool


class ToolFailure(Exception):
    """A public error code, without arguments or subprocess output."""

    def __init__(self, status: str) -> None:
        self.status = status
