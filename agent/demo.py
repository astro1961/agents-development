"""Safe Decimal arithmetic tool (no eval) and offline demo provider."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext

from .providers import Answer, ModelResponse, Provider, Request
from .tools import (
    Arguments,
    InvalidArguments,
    Parameter,
    Registry,
    Tool,
    ToolCall,
    ToolSpec,
    text_arg,
)

_MAX_EXPR_LEN = 200
_MAX_TOKENS = 80
_MAX_DEPTH = 16
_MAX_EXP = 100
_MAX_RESULT_DIGITS = 40
_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|(\*\*|[+\-*/()%]))")
_JOBS = (
    "Python-разработчик · Тестовая компания А · удалённо",
    "Go-разработчик · Тестовая компания Б · офис",
    "Аналитик данных · Тестовая компания В · Python, SQL · удалённо",
)


@dataclass(frozen=True)
class _Value:
    number: Decimal
    percent: bool = False


def _normalize_expr(raw: str) -> str:
    text = raw.strip()
    if not text or len(text) > _MAX_EXPR_LEN or not text.isprintable():
        raise InvalidArguments
    text = (
        text.replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("\u2212", "-")
        .replace("^", "**")
    )
    # Allow Russian decimal commas between digits (e.g. 15,5 -> 15.5).
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    if any(ch not in "0123456789.+-*/()% \t" for ch in text):
        raise InvalidArguments
    return text


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if not match:
            raise InvalidArguments
        num, op = match.groups()
        tokens.append(("NUM", num) if num is not None else ("OP", op))
        if len(tokens) > _MAX_TOKENS:
            raise InvalidArguments
        pos = match.end()
    if not tokens:
        raise InvalidArguments
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Decimal:
        val = self._expr(0)
        if self.pos != len(self.tokens):
            raise InvalidArguments
        return val.number / Decimal(100) if val.percent else val.number

    def _real(self, value: _Value) -> Decimal:
        return value.number / Decimal(100) if value.percent else value.number

    def _expr(self, depth: int) -> _Value:
        if depth > _MAX_DEPTH:
            raise InvalidArguments
        left = self._term(depth)
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._consume()[1]
            right = self._term(depth)
            # In addition/subtraction, bare `10 + 15%` means +15% of 10 (=11.5);
            # parenthesized `10 + (15%)` evaluates (15%) to 0.15 first (=10.15).
            if right.percent and not left.percent:
                delta = left.number * (right.number / Decimal(100))
                res = left.number + delta if op == "+" else left.number - delta
                left = _Value(res, False)
            else:
                lnum = self._real(left)
                rnum = self._real(right)
                left = _Value(lnum + rnum if op == "+" else lnum - rnum, False)
        return left

    def _term(self, depth: int) -> _Value:
        if depth > _MAX_DEPTH:
            raise InvalidArguments
        left = self._unary(depth)
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
            op = self._consume()[1]
            right = self._unary(depth)
            lnum = self._real(left)
            rnum = self._real(right)
            if op == "*":
                left = _Value(lnum * rnum, False)
            else:
                if rnum == 0:
                    raise InvalidArguments
                left = _Value(lnum / rnum, False)
        return left

    def _unary(self, depth: int) -> _Value:
        if depth > _MAX_DEPTH:
            raise InvalidArguments
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._consume()[1]
            inner = self._unary(depth + 1)
            return _Value(-inner.number if op == "-" else inner.number, inner.percent)
        return self._power(depth)

    def _power(self, depth: int) -> _Value:
        if depth > _MAX_DEPTH:
            raise InvalidArguments
        base = self._postfix(depth)
        if (tok := self._peek()) is not None and tok == ("OP", "**"):
            self._consume()
            exp_val = self._unary(depth + 1)
            exp = self._real(exp_val)
            bnum = self._real(base)
            if exp != exp.to_integral_value() or abs(exp) > _MAX_EXP:
                raise InvalidArguments
            if bnum == 0 and exp < 0:
                raise InvalidArguments
            if abs(bnum) > Decimal("1e12") and abs(exp) > 6:
                raise InvalidArguments
            return _Value(bnum ** int(exp), False)
        return base

    def _postfix(self, depth: int) -> _Value:
        val = self._atom(depth)
        if (tok := self._peek()) is not None and tok == ("OP", "%"):
            self._consume()
            if val.percent:
                raise InvalidArguments
            return _Value(val.number, True)
        return val

    def _atom(self, depth: int) -> _Value:
        if depth > _MAX_DEPTH:
            raise InvalidArguments
        tok = self._peek()
        if tok is None:
            raise InvalidArguments
        if tok[0] == "NUM":
            self._consume()
            try:
                num = Decimal(tok[1])
            except InvalidOperation:
                raise InvalidArguments from None
            if not num.is_finite():
                raise InvalidArguments
            return _Value(num, False)
        if tok == ("OP", "("):
            self._consume()
            inner = self._expr(depth + 1)
            if self._peek() != ("OP", ")"):
                raise InvalidArguments
            self._consume()
            return _Value(self._real(inner), False)
        raise InvalidArguments


def evaluate_expression(raw: str) -> Decimal:
    tokens = _tokenize(_normalize_expr(raw))
    with localcontext() as ctx:
        ctx.prec = 28
        try:
            result = _Parser(tokens).parse()
        except (InvalidOperation, OverflowError, ZeroDivisionError):
            raise InvalidArguments from None
    if not result.is_finite():
        raise InvalidArguments
    if result == 0:
        return Decimal(0)
    return result


def _format_number(value: Decimal) -> str:
    if value == 0:
        return "0"
    if value == value.to_integral_value() and abs(value) < Decimal(f"1e{_MAX_RESULT_DIGITS}"):
        return str(value.to_integral_value())
    plain = format(value.normalize(), "f")
    if "." in plain:
        plain = plain.rstrip("0").rstrip(".")
    if len(plain.lstrip("-").replace(".", "")) > _MAX_RESULT_DIGITS:
        return format(value.normalize(), "g")
    return plain


def calculate(args: Arguments, timeout: float) -> str:
    return _format_number(evaluate_expression(text_arg(args, "expression")))


def _looks_like_math(text: str) -> bool:
    if not any(op in text for op in "+-*/×÷^%"):
        return False
    try:
        tokens = _tokenize(_normalize_expr(text))
    except InvalidArguments:
        return False
    return any(kind == "NUM" for kind, _ in tokens)


def search_demo_jobs(args: Arguments, timeout: float) -> str:
    query = text_arg(args, "query").strip().casefold()
    matches = [job for job in _JOBS if query in job.casefold()]
    return "Учебные вакансии (вымышленные)\n" + ("\n".join(matches) or "Совпадений нет.")


def basic_tools() -> tuple[Tool, ...]:
    return (
        Tool(
            ToolSpec(
                "calculate",
                "Точный калькулятор Decimal: дроби, скобки, несколько операций, степени и проценты "
                "(например, (120 + 30) * 1.15 или 1000 - 15%).",
                {
                    "expression": Parameter(
                        description=("Арифметическое выражение: числа, скобки, +, -, *, /, **, %")
                    )
                },
            ),
            calculate,
        ),
        Tool(
            ToolSpec("search_demo_jobs", "Поиск по учебным вакансиям", ("query",)),
            search_demo_jobs,
        ),
    )


def demo_registry(*extra: Tool) -> Registry:
    return Registry(*extra, *basic_tools())


class DemoProvider(Provider):
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        decision = self._decide(request)
        return ModelResponse(
            decision, finish_reason="stop" if isinstance(decision, Answer) else "tool_calls"
        )

    def _decide(self, request: Request) -> Answer | ToolCall:
        if request.messages and request.messages[-1].role == "tool":
            return Answer(request.messages[-1].content)
        text = next(
            (m.content.strip() for m in reversed(request.messages) if m.role == "user"),
            "",
        )
        if _looks_like_math(text):
            return ToolCall("calculate", {"expression": text})
        search = re.fullmatch(r"вакансии\s+(.+)", text, re.IGNORECASE)
        if search:
            return ToolCall("search_demo_jobs", {"query": search[1]})
        if request.demo_query:
            return request.demo_query(text)
        return Answer(
            "Локальный деморежим. Примеры запросов — «12 * 7», «1000 - 15%» и «вакансии Python»."
        )
