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
from .tools import Arguments, Parameter, RejectedArguments, Tool, ToolFailure, ToolSpec, text_arg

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


def _json_strings(text: str, question: str) -> str | None:
    """Validate links in decoded JSON strings, without mistaking arrays for citations."""
    if not text.lstrip().startswith(("{", "[")):
        return None
    if re.fullmatch(r"\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]\s*", text) and not re.search(
        r"\b(?:json|массив\w*|array)\b", question, re.I
    ):
        return None
    try:
        stack = [json.loads(text, object_pairs_hook=list)]
    except (ValueError, RecursionError):
        return None
    strings: list[str] = []
    while stack:
        value = stack.pop()
        if isinstance(value, (list, tuple)):
            stack.extend(reversed(value))
        elif isinstance(value, str):
            strings.append(value)
    return "\n|\n".join(strings)


_CITATION_HINTS = {
    "unknown_source": "В ответе есть неизвестный номер источника.",
    "invalid_group": "Не удалось проверить группу источников. Раздели её на отдельные ссылки.",
    "unverified_url": "URL не совпадает с допустимыми источниками.",
    "mismatched_link": "Номер и URL в ссылке относятся к разным источникам.",
    "invalid_link": "Недопустимый формат ссылки.",
}


def _expand_group(match: re.Match[str], limit: int) -> str:
    group = match[1]
    if re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)+\s*", group):
        ids = [part.strip() for part in group.split(",")]
    elif span := re.fullmatch(r"\s*([1-9]\d{0,7})\s*[-–—]\s*([1-9]\d{0,7})\s*", group):
        start, end = map(int, span.groups())
        if not 1 <= end - start < limit:
            return match[0]
        ids = [str(index) for index in range(start, end + 1)]
    else:
        return match[0]
    return " ".join(f"[{key}]" for key in ids)


class Web:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.sources: dict[str, Source] = {}
        self.current_ids: list[str] = []
        self.begin("")

    def reset(self) -> None:
        self.sources.clear()
        self.begin("")

    def begin(self, question: str) -> None:
        self.current_ids.clear()
        self.requested = False
        self.citation_issue = ""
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
                    "Веб-поиск через Tavily.",
                    {
                        "query": Parameter(
                            description="Поисковый запрос (site:домен только для docs)"
                        )
                    },
                    sends_external=True,
                    untrusted_output=True,
                    domain="web",
                ),
                self.search,
            ),
            Tool(
                ToolSpec(
                    "web_extract",
                    "Прочитать страницу по номеру [N] из поиска или публичному URL.",
                    {"source": Parameter(description="Номер [N] или URL")},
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
            info = f"{title} ({urlsplit(url).netloc})\nURL: {url}"
            if size + len(info) + len(str(len(self.sources) + 1)) + 23 >= self.limit:
                break
            key = self._register(url, title)
            if key not in self.current_ids:
                self.current_ids.append(key)
            header = f"[{key}] {info}"
            text = f"{header}\n{snippet}"[: self.limit - size]
            chunks.append(text)
            used.add(url)
            size += len(text) + 2
        return "\n\n".join(chunks) or "Нет подходящих источников."

    def extract(self, args: Arguments, timeout: float) -> str:
        ref = text_arg(args, "source").strip()
        marker = re.fullmatch(r"\[(\d+)\]", ref)
        key_ref = marker[1] if marker else ref
        source = self.sources.get(key_ref)
        known_urls = {s.url for s in self.sources.values()}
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
            if key not in self.current_ids:
                self.current_ids.append(key)
            return f"[{key}] {self.sources[key].title}\nURL: {returned}\n{content}"[: self.limit]
        return "Текст страницы недоступен. Используй другие результаты или уточни запрос."

    def retry_hint(self) -> str:
        ids = " ".join(f"[{key}]" for key in self.current_ids) or "нет"
        return (
            f"Исправь ссылки. {_CITATION_HINTS[self.citation_issue]} "
            f"Допустимые номера текущего поиска — {ids}. "
            "Не пиши URL, программа добавит проверенные ссылки."
        )

    def answer(self, text: str) -> str | None:
        """Check visible references against this task. None requests a single rewrite."""
        self.citation_issue = ""
        if not self.used and not self.requested:
            return text
        decoded = _json_strings(text, self.question)
        defined_footnotes = set(
            re.findall(r"(?m)^\s*\[\^\s*(\d+)\s*\]:", text if decoded is None else decoded)
        )
        if decoded is None:
            text = re.sub(
                r"\[([0-9 \t,–—-]+)\](?!\()",
                lambda m: _expand_group(m, len(self.current_ids)),
                text,
            )
            text = re.sub(
                r"\[\^\s*(\d+)\s*\](?!:)",
                lambda m: m.group(0) if m.group(1) in defined_footnotes else f"[{m.group(1)}]",
                text,
            )
        references = re.sub(
            r"(?i)\b(?:пункт(?:ы|а|у|е|ом)?|п\.|раздел(?:а|е)?|section)\s+\[\s*\d+\s*\](?!\()",
            "",
            text if decoded is None else decoded,
        )
        ids = list(dict.fromkeys(re.findall(r"\[\s*(\d+)\s*\]", references)))
        if decoded is not None:
            for key in re.findall(r"\[\^\s*(\d+)\s*\](?!:)", references):
                if key not in defined_footnotes and key not in ids:
                    ids.append(key)
        if any(key not in self.current_ids for key in ids):
            self.citation_issue = "unknown_source"
            return None
        if re.search(r"\[\^?\s*\d+\s*[,;–—-]", references):
            self.citation_issue = "invalid_group"
            return None
        allowed = {self.sources[key].url for key in (ids or self.current_ids)}
        urls = re.findall(r"""(?i)(?:https?://|\bwww\.)[^\s<>"']+""", references)
        cited = set()
        for token in urls:
            url = token if token in allowed else token.rstrip(".,;:!?)»*")
            if url not in allowed:
                self.citation_issue = "unverified_url"
                return None
            cited.add(url)
        for key, target in re.findall(r"\[\s*(\d+)\s*\]\(\s*([^\s)]+)", references):
            if self.sources[key].url != target:
                self.citation_issue = "mismatched_link"
                return None
        if re.search(r"(?i)\]\(\s*(?!https?://)\S", references):
            self.citation_issue = "invalid_link"
            return None
        if decoded is not None:
            return text
        if not self.current_ids:
            notice = (
                "Веб-поиск не дал подходящих источников."
                if self.used
                else "Веб-проверка не выполнена."
            )
            return f"{notice}\n\n{text.rstrip()}"
        missing = [key for key in (ids or self.current_ids) if self.sources[key].url not in cited]
        if not missing or (cited and not ids):
            return text
        return text.rstrip() + "\n\nИсточники\n" + self.links(missing)

    def links(self, ids: list[str] | None = None) -> str:
        keys = list(self.sources) if ids is None else ids
        return "\n".join(f"[{k}] {self.sources[k].title}\n    {self.sources[k].url}" for k in keys)
