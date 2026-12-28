"""Task-local web evidence. Only the host assigns source IDs and renders links."""

import ipaddress
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .observability import LOG
from .storage import has_secret
from .tools import Arguments, RejectedArguments, Tool, ToolFailure, ToolSpec, text_arg

_IPV6_EMBEDDED = (
    ipaddress.IPv6Network("::/96"),
    ipaddress.IPv6Network("::ffff:0:0:0/96"),
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
)
_BLOCKED_SUFFIXES = (".localhost", ".internal", ".local", ".home.arpa")


@dataclass(frozen=True)
class Source:
    title: str
    url: str


def _valid_ipv6(address: ipaddress.IPv6Address) -> bool:
    if not address.is_global or address.is_multicast:
        return False
    if any(address in net for net in _IPV6_EMBEDDED):
        return False
    for embedded in (address.ipv4_mapped, address.sixtofour):
        if embedded is not None and (not embedded.is_global or embedded.is_multicast):
            return False
    if address.teredo is not None:
        if any(not ip.is_global or ip.is_multicast for ip in address.teredo):
            return False
    return True


def public_url(value: str) -> str:
    if (
        not value
        or len(value) > 1500
        or any(not c.isprintable() or c.isspace() or c in '\\<>"' for c in value)
    ):
        return ""
    try:
        parts = urlsplit(value)
        raw_host = parts.hostname or ""
        expected_port = 443 if parts.scheme == "https" else 80
        if (
            parts.scheme not in {"https", "http"}
            or parts.username is not None
            or parts.port not in (None, expected_port)
            or not raw_host
            or "%" in raw_host
            or re.search(r"(?i)(token|password|signature|api[_-]?key|secret)=", parts.query)
        ):
            return ""
        if ":" in raw_host:
            if not raw_host.isascii():
                return ""
            address = ipaddress.IPv6Address(raw_host)
            if not _valid_ipv6(address):
                return ""
            netloc = f"[{address}]"
        else:
            host = raw_host.encode("idna").decode("ascii").rstrip(".").lower()
            if not host or host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
                return ""
            try:
                v4 = ipaddress.IPv4Address(host)
            except ValueError:
                if "." not in host or re.fullmatch(
                    r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*", host
                ):
                    return ""
            else:
                if not v4.is_global or v4.is_multicast:
                    return ""
            netloc = host
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit(parts._replace(netloc=netloc, fragment=""))
    except (ValueError, UnicodeError):
        return ""


def _same_page(original: str, returned: str) -> bool:
    if not returned:
        return False
    if original == returned:
        return True
    left, right = urlsplit(original), urlsplit(returned)
    return (
        (left.scheme == right.scheme or (left.scheme, right.scheme) == ("http", "https"))
        and all(p.port in (None, 443 if p.scheme == "https" else 80) for p in (left, right))
        and (left.hostname or "").rstrip(".").removeprefix("www.")
        == (right.hostname or "").rstrip(".").removeprefix("www.")
        and left.path.removesuffix("/") == right.path.removesuffix("/")
        and left.query == right.query
    )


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
    words = sorted(
        set(re.findall(r"\w{4,}", question[:2000].casefold()))
        - {"search", "https", "ответь", "найди"},
        key=len,
        reverse=True,
    )[:64]
    if not words:
        return text[:limit]
    width = min(1100, limit - 10)
    sections = [text[i : i + width] for i in range(0, len(text), width)]

    def score(i: int) -> int:
        fragment = sections[i].casefold()
        return sum(min(fragment.count(w), 3) * len(w) for w in words)

    chosen = sorted(range(len(sections)), key=score, reverse=True)[: max(1, limit // (width + 5))]
    return " […] ".join(sections[i] for i in sorted(chosen))[:limit]


_SITE = re.compile(
    r"(?i)(?:^|\s)site:([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\.[a-z]{2,})(?=\s|$)"
)
_MAX_TAVILY_BYTES = 4_000_000
_TAVILY_ENV = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TAVILY_API_KEY",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)


def _tavily_binary() -> str:
    custom = os.environ.get("AGENT_TAVILY_BIN", "").strip()
    if custom:
        path = Path(custom)
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise FileNotFoundError("Invalid AGENT_TAVILY_BIN")
        if not os.access(path, os.X_OK):
            raise PermissionError("Unexecutable AGENT_TAVILY_BIN")
        return str(path)
    binary = shutil.which("tavily-search")
    if not binary:
        raise FileNotFoundError("tavily-search")
    return binary


def _tavily_env() -> dict[str, str]:
    env = {key: value for key in _TAVILY_ENV if (value := os.environ.get(key)) is not None}
    env.setdefault("PATH", os.defpath)
    return env


def _tavily(
    argument: str, timeout: float, *, extract: bool, domain: str = ""
) -> list[dict[str, object]]:
    start = time.monotonic()
    deadline = start + timeout
    flags = ["--extract"] if extract else ["--no-answer", "-n", "5"]
    if domain:
        flags.append(f"--include-domains={domain}")
    LOG.info("web_extract_started" if extract else "web_search_started")
    try:
        if timeout <= 0:
            raise TimeoutError
        command = [
            _tavily_binary(),
            "--json",
            "--timeout",
            str(max(1, min(int(timeout), 20))),
            *flags,
            "--",
            argument,
        ]
        with subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_tavily_env(),
            start_new_session=True,
        ) as proc:
            try:
                assert proc.stdout is not None
                output = bytearray()
                with selectors.DefaultSelector() as selector:
                    selector.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise TimeoutError
                        chunk = os.read(
                            proc.stdout.fileno(),
                            min(65536, _MAX_TAVILY_BYTES + 1 - len(output)),
                        )
                        if not chunk:
                            break
                        output.extend(chunk)
                        if len(output) > _MAX_TAVILY_BYTES:
                            raise ValueError("output_limit")
                if proc.wait(timeout=max(0.0, deadline - time.monotonic())) != 0:
                    raise ValueError("nonzero_exit")
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
        payload = json.loads(output)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError
        results = [r for r in payload["results"] if isinstance(r, dict)]
    except (subprocess.TimeoutExpired, TimeoutError):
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
        self.previous_sources: dict[str, Source] = {}
        self.begin("")

    def reset(self) -> None:
        self.sources.clear()
        self.previous_sources.clear()
        self.begin("")

    def begin(self, question: str) -> None:
        if self.sources:
            self.previous_sources = dict(self.sources)
        self.sources.clear()
        self.cited: tuple[str, ...] = ()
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
                    sends_external=True,
                    untrusted_output=True,
                    domain="web",
                ),
                self.search,
            ),
            Tool(
                ToolSpec(
                    "web_extract",
                    "source — номер результата или публичный URL из вопроса.",
                    ("source",),
                    sends_external=True,
                    untrusted_output=True,
                    domain="web",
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

    def search(self, args: Arguments, timeout: float) -> str:
        query = text_arg(args, "query").strip()
        if len(query) > 512 or not query.isprintable() or has_secret(query):
            raise RejectedArguments
        self.searches += 1
        site = _SITE.search(self.question) or _SITE.search(query)
        domain = site[1].lower() if site and len(site[1]) <= 253 else ""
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

    def extract(self, args: Arguments, timeout: float) -> str:
        ref = text_arg(args, "source").strip()
        marker = re.fullmatch(r"\[(\d+)\]", ref)
        key_ref = marker[1] if marker else ref
        source = self.sources.get(key_ref) or self.previous_sources.get(key_ref)
        known_urls = {s.url for s in self.sources.values()} | {
            s.url for s in self.previous_sources.values()
        }
        url = source.url if source else public_url(ref)
        if not url or (
            not source
            and url not in known_urls
            and ref
            not in [u.rstrip(".,;!?)") for u in re.findall(r'https?://[^\s<>"]+', self.question)]
        ):
            raise RejectedArguments
        self.extracts += 1
        raw = _tavily(url, timeout, extract=True)
        for row in raw:
            content = excerpt(row.get("raw_content"), self.question, self.limit)
            returned = public_url(str(row.get("url", "")))
            if not content or not _same_page(url, returned):
                continue
            title = _clean(row.get("title"), 140) or (source.title if source else "")
            key = self._register(url, title)
            self.sources[key] = Source(self.sources[key].title, returned)
            return f"[{key}] {self.sources[key].title}\n{content}"[: self.limit]
        return "Текст страницы недоступен. Используй другие результаты или уточни запрос."

    def links(self, ids: list[str] | None = None) -> str:
        keys = list(self.sources) if ids is None else ids
        return "\n".join(f"[{k}] {self.sources[k].title}\n    {self.sources[k].url}" for k in keys)

    def has_fabricated_refs(self, text: str) -> bool:
        """True if prose contains unknown citation IDs, multi-citations, or raw URLs."""
        prose = re.sub(r"(?s)```.*?```|`[^`\n]*`", " ", text)
        ids = list(dict.fromkeys(re.findall(r"(?<!\w)\[([0-9]+)\]", prose)))
        if any(i not in self.sources for i in ids):
            return True
        if re.search(r"(?i)https?://|www\.|\]\(", text):
            return True
        return bool(
            re.search(r"(?<!\w)\[\d+\s*[,;–—\-\s]\s*\d+", prose)
            or re.search(r"(?<!\w)\[\d+\s*[,;–—-]", prose)
        )

    def answer(self, text: str) -> str | None:
        """Validate references in prose and render web links only from current evidence."""
        if self.used and not self.sources:
            return "Не удалось найти подходящие источники. Попробуйте уточнить запрос."
        if not self.used:
            stripped = text.strip()
            if stripped.startswith(("[", "{")):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, (list, dict)):
                    return text
        prose = re.sub(r"(?s)```.*?```|`[^`\n]*`", " ", text)
        if not self.used:
            prose = re.sub(r"(?i)https?://[^\s<>]+", " ", prose)
            # Ignore explicit local document references like "пункт [1]", "приложения [1] и [2]",
            # "разделы [1], [2] и [3]", or "sections [1] and [2]".
            prose = re.sub(
                r"(?i)\b(?:пункт[а-яё]*|п\.|раздел[а-яё]*|приложени[а-яё]*|глав[а-яё]*|"
                r"строк[а-яё]*|таблиц[а-яё]*|рисун[а-яё]*|параграф[а-яё]*|элемент[а-яё]*|"
                r"индекс[а-яё]*|section[s]?|appendix|appendices|annex(?:es)?|item[s]?|"
                r"line[s]?|row[s]?|table[s]?|figure[s]?)"
                r"\s*\[\d+(?:\s*[,–—-]\s*\d+)*\](?:\s*(?:,|и|или|and|or|[–—-])\s*\[\d+\])*",
                " ",
                prose,
            )
            # Ignore inline JSON array literals like `items: [1]` or `= [1, 2]`.
            prose = re.sub(r"[:=]\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]", " ", prose)
        ids = list(dict.fromkeys(re.findall(r"(?<!\w)\[([0-9]+)\]", prose)))
        multi = re.search(r"(?<!\w)\[\d+\s*[,;–—\-\s]\s*\d+", prose)
        if not self.used:
            return None if (ids or multi) else text
        if (
            not ids
            or multi
            or any(i not in self.sources for i in ids)
            or re.search(r"(?i)https?://|www\.|\]\(", text)
            or re.search(r"(?<!\w)\[\d+\s*[,;–—-]", prose)
        ):
            return None
        self.cited = tuple(ids)
        return text.rstrip() + "\n\nИсточники\n" + self.links(ids)
