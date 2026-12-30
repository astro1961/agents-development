"""Only explicitly registered, permitted tools can run."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Literal

LAYOUT_TOOLS = frozenset({"chart_image", "image_render", "image_compose"})
IMAGE_TOOLS = LAYOUT_TOOLS | {"image_generate"}

Value = str | int | bool
Arguments = Mapping[str, Value]


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidArguments("В JSON повторяются ключи")
    return result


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
    omit_blank: bool = True

    def __post_init__(self) -> None:
        if (
            self.kind not in ("str", "int", "bool", "enum")
            or type(self.required) is not bool
            or type(self.allow_empty) is not bool
            or type(self.omit_blank) is not bool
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

    @cached_property
    def context_chars(self) -> int:
        """Only count the frozen definition once. The active set changes each step."""
        return (
            len(self.name)
            + len(self.description)
            + len(json.dumps(self.schema(), ensure_ascii=False))
        )

    def function_definition(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema(),
            },
        }

    @cached_property
    def function_bytes(self) -> int:
        """Cache the byte count, never a mutable payload shared between requests."""
        return len(json.dumps(self.function_definition(), ensure_ascii=False).encode("utf-8"))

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
    google_thought_signature: str | None = field(default=None, compare=False, repr=False)
    approval_detail: str = field(default="", compare=False, repr=False)


def canonical_call(call: ToolCall) -> tuple[str, tuple[tuple[str, Value], ...]]:
    """Normalize selectors, preserving every character of write payloads."""
    exact = {"content", "old_text", "new_text", "data"}
    items = sorted(
        (k, v.strip() if isinstance(v, str) and k not in exact else v)
        for k, v in call.arguments.items()
    )
    return (call.name, tuple(items))


def clean_optional_args(spec: ToolSpec, args: Mapping[str, object]) -> dict[str, Value]:
    """Drop null or blank strings passed by LLMs for optional non-empty parameters."""
    cleaned: dict[str, object] = {}
    for key, value in args.items():
        param = spec.parameters.get(key)
        if param is not None and not param.required and param.omit_blank:
            if value is None:
                continue
            if isinstance(value, str) and not value.strip() and not param.allow_empty:
                continue
        cleaned[key] = value
    return cleaned  # type: ignore[return-value]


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
        if not isinstance(args, Mapping):
            raise InvalidArguments("аргументы должны быть объектом JSON")
        unknown = sorted(args.keys() - tool.spec.parameters.keys())
        if unknown:
            allowed_keys = ", ".join(tool.spec.parameters)
            raise InvalidArguments(
                f"неизвестные параметры: {', '.join(unknown)}; допустимы: {allowed_keys}"
            )
        missing = [
            key for key, param in tool.spec.parameters.items() if param.required and key not in args
        ]
        if missing:
            raise InvalidArguments(f"отсутствуют обязательные параметры: {', '.join(missing)}")
        for key, param in tool.spec.parameters.items():
            if key in args and not param.accepts(args[key]):
                if param.choices:
                    expect = f"одно из ({', '.join(param.choices)})"
                elif param.kind == "int":
                    expect = "целое число"
                elif param.kind == "bool":
                    expect = "true или false"
                else:
                    expect = "непустая строка"
                raise InvalidArguments(f"некорректный параметр {key} (ожидается: {expect})")
        return tool


class ToolFailure(Exception):
    """A public error code, without arguments or subprocess output."""

    def __init__(self, status: str) -> None:
        self.status = status
