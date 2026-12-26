"""Task-local web evidence. Only the host assigns source IDs and renders links."""

import ipaddress
import json
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from .observability import LOG
from .tools import InvalidArguments, Tool, ToolFailure, ToolSpec


@dataclass(frozen=True)
class Source:
    title: str
    url: str


def public_url(value: str) -> str:
    if (
        not value
        or len(value) > 1500
        or any(not c.isprintable() or c.isspace() or c in '\\<>"' for c in value)
    ):
        return ""
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").rstrip(".")
        if (
            parts.scheme not in {"https", "http"}
            or parts.username is not None
            or parts.port not in (None, 80, 443)
            or "." not in host
            or host.endswith((".localhost", ".internal", ".local"))
            or re.search(r"(?i)(token|password|signature|api[_-]?key|secret)=", parts.query)
        ):
            return ""
        if re.fullmatch(r"[0-9.]+", host) and not ipaddress.ip_address(host).is_global:
            return ""
        return urlunsplit(parts._replace(fragment=""))
    except ValueError:
        return ""


def _clean(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())[:limit]


def excerpt(value: object, question: str, limit: int) -> str:
    """Select nearby paragraphs even when a long manual starts with a contents page."""
    if not isinstance(value, str):
        return ""
    text = _clean(value[:500_000], 500_000)
    if len(text) <= limit or limit < 600:
        return text[:limit]
    words = set(re.findall(r"\w{4,}", question.casefold())) - {"search", "https", "ответь", "найди"}
    if not words:
        return text[:limit]
    width = min(1100, limit - 10)
    sections = [text[i : i + width] for i in range(0, len(text), width)]

    def score(i: int) -> int:
        fragment = sections[i].casefold()
        return sum(min(fragment.count(w), 3) * len(w) for w in words)

    chosen = sorted(range(len(sections)), key=score, reverse=True)[: max(1, limit // (width + 5))]
    return " […] ".join(sections[i] for i in sorted(chosen))[:limit]


_SITE = re.compile(r"(?i)(?:^|\s)site:([a-z0-9.-]+\.[a-z]{2,})(?=\s|$)")


def _tavily(
    argument: str, timeout: float, *, extract: bool, domain: str = ""
) -> list[dict[str, object]]:
    start = time.monotonic()
    flags = ["--extract"] if extract else ["--no-answer", "-n", "5"]
    if domain:
        flags.extend(["--include-domains", domain])
    LOG.info("web_extract_started" if extract else "web_search_started")
    try:
        proc = subprocess.run(
            [
                "tavily-search",
                "--json",
                "--timeout",
                str(max(1, min(int(timeout), 20))),
                *flags,
                "--",
                argument,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        )
        if len(proc.stdout) > 4_000_000:
            raise ValueError
        payload = json.loads(proc.stdout)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError
        results = [r for r in payload["results"] if isinstance(r, dict)]
    except subprocess.TimeoutExpired:
        LOG.warning("web_timeout")
        raise TimeoutError from None
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError):
        LOG.warning("web_unavailable")
        raise ToolFailure("web_unavailable") from None
    LOG.info(
        "web_finished",
        extra={"rows": len(results), "duration_ms": int((time.monotonic() - start) * 1000)},
    )
    return results


class Web:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.sources: dict[str, Source] = {}
        self.begin("")

    def begin(self, question: str) -> None:
        self.sources.clear()
        self.question = question
        self.searches = 0
        self.extracts = 0

    @property
    def used(self) -> bool:
        return bool(self.searches or self.extracts)

    def tools(self) -> tuple[Tool, ...]:
        return (
            Tool(
                ToolSpec(
                    "web_search",
                    "Поиск. Для первоисточника используй query вида site:example.org запрос.",
                    ("query",),
                ),
                self.search,
            ),
            Tool(
                ToolSpec(
                    "web_extract",
                    "source — номер результата или публичный URL из вопроса.",
                    ("source",),
                ),
                self.extract,
            ),
        )

    def _register(self, url: str, title: str) -> str:
        for key, source in self.sources.items():
            if source.url == url:
                return key
        key = str(len(self.sources) + 1)
        self.sources[key] = Source(title or urlsplit(url).netloc, url)
        return key

    def search(self, args: Mapping[str, str], timeout: float) -> str:
        query = args["query"].strip()
        if (
            len(query) > 512
            or not query.isprintable()
            or re.search(
                r"(?i)(?:password|token|api[_-]?key|secret)\s*[=:]|(?:sk-|tvly-|nvapi-)[a-z0-9_-]{8,}",
                query,
            )
        ):
            raise InvalidArguments
        self.searches += 1
        site = _SITE.search(self.question) or _SITE.search(query)
        domain = site[1].lower() if site else ""
        raw = _tavily(_SITE.sub(" ", query).strip() or query, timeout, extract=False, domain=domain)
        chunks = []
        used = set()
        size = 0
        for row in raw[:5]:
            url = public_url(str(row.get("url", "")))
            host = urlsplit(url).hostname or ""
            if domain and host != domain and not host.endswith("." + domain):
                continue
            snippet = excerpt(row.get("content"), self.question, 800)
            if not url or not snippet or url in used:
                continue
            title = _clean(row.get("title"), 140)
            prefix = f"{title} ({urlsplit(url).netloc})"
            if size + len(prefix) + 20 >= self.limit:
                break
            key = self._register(url, title)
            text = f"[{key}] {prefix}\n{snippet}"[: self.limit - size]
            chunks.append(text)
            used.add(url)
            size += len(text) + 2
        return "\n\n".join(chunks) or "Нет подходящих источников."

    def extract(self, args: Mapping[str, str], timeout: float) -> str:
        ref = args["source"].strip()
        marker = re.fullmatch(r"\[(\d+)\]", ref)
        source = self.sources.get(marker[1] if marker else ref)
        url = source.url if source else public_url(ref)
        if not url or (
            not source
            and url not in {s.url for s in self.sources.values()}
            and ref
            not in [u.rstrip(".,;!?)") for u in re.findall(r'https?://[^\s<>"]+', self.question)]
        ):
            raise InvalidArguments
        self.extracts += 1
        raw = _tavily(url, timeout, extract=True)
        for row in raw:
            content = excerpt(row.get("raw_content"), self.question, self.limit)
            if not content or public_url(str(row.get("url", ""))) != url:
                continue
            key = self._register(url, _clean(row.get("title"), 140))
            return f"[{key}] {self.sources[key].title}\n{content}"[: self.limit]
        return "Текст страницы недоступен. Используй другие результаты или уточни запрос."

    def links(self, ids: list[str] | None = None) -> str:
        keys = list(self.sources) if ids is None else ids
        return "\n".join(f"[{k}] {self.sources[k].title}\n    {self.sources[k].url}" for k in keys)

    def answer(self, text: str) -> str | None:
        """Require references to this task's evidence, never accept model-authored URLs."""
        if self.used and not self.sources:
            return "Не удалось найти подходящие источники. Попробуйте уточнить запрос."
        ids = list(dict.fromkeys(re.findall(r"\[([0-9]+)\]", text)))
        if not self.used and not ids and not re.search(r"(?i)https?://|www\.", text):
            return text
        if (
            not ids
            or any(i not in self.sources for i in ids)
            or re.search(r"(?i)https?://|www\.|\]\(|\[\d+\s*[,–-]", text)
        ):
            return None
        return text.rstrip() + "\n\nИсточники\n" + self.links(ids)
