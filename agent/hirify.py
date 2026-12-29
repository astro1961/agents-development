"""Explicit, read-only commands for the Hirify Agent API. No model-facing tools."""

import json
import time
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode

from .credentials import HIRIFY, credential
from .observability import LOG, safe
from .storage import has_secret, mask_secrets

_BASE = "/api/agent/vacancies"
_LIMIT = 512 * 1024
_INVALID = "Не удалось проверить ответ Hirify."


class HirifyError(Exception):
    """Public local-command error. Never include remote text or request parameters."""


def _get(path: str, key: str) -> object:
    start = time.monotonic()
    connection = HTTPSConnection("api.hirify.me", timeout=10)
    status = 0
    LOG.info("hirify_started")
    try:
        connection.request(
            "GET", path, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"}
        )
        response = connection.getresponse()
        status = response.status
        if status in (401, 403):
            raise HirifyError("Проверьте HIRIFY_AGENT_KEY и разрешение agent:read.")
        if status == 429:
            raise HirifyError("Hirify ограничил число запросов. Повтор отключён.")
        if status != 200:
            raise HirifyError("Hirify не выполнил запрос.")
        raw = bytearray()
        while len(raw) <= _LIMIT:
            left = start + 10 - time.monotonic()
            if left <= 0:
                raise TimeoutError
            if connection.sock:
                connection.sock.settimeout(left)
            chunk = response.read1(min(65536, _LIMIT + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
        if len(raw) > _LIMIT:
            raise HirifyError(_INVALID)
        body = json.loads(raw)
        if not isinstance(body, dict) or body.get("ok") is not True:
            raise HirifyError(_INVALID)
        return body.get("data")
    except (ValueError, RecursionError, HTTPException, OSError):
        raise HirifyError("Не удалось прочитать ответ Hirify. Автоповтор отключён.") from None
    finally:
        connection.close()
        LOG.info(
            "hirify_finished",
            extra={"status": status, "duration_ms": round((time.monotonic() - start) * 1000)},
        )


def _field(value: object, limit: int = 180) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(mask_secrets(safe(value)).split())
    return text if len(text) <= limit else text[:limit] + "… [обрезано]"


class Hirify:
    def __init__(self) -> None:
        self.cache: dict[str, str | None] = {}
        self.cards: dict[str, str] = {}
        self.pending = ""
        LOG.info("hirify_ready")

    def reset(self) -> None:
        self.cache.clear()
        self.cards.clear()
        self.pending = ""

    def command(self, cmd: str, arg: str) -> str:
        previous, self.pending = self.pending, ""
        ident = ""
        if cmd == "/jobs":
            if not arg or len(arg) > 120 or not arg.isprintable() or has_secret(arg):
                raise HirifyError(
                    "Укажите публичный запрос до 120 символов, например /jobs Python."
                )
            path = _BASE + "?" + urlencode({"search": arg, "per_page": 5, "mode": "compact"})
        elif cmd == "/job":
            if arg.casefold() == "отмена":
                return "Открытие вакансии отменено."
            parts = arg.split()
            if not parts or parts[0] not in self.cards or parts[1:] not in ([], ["открыть"]):
                raise HirifyError("Сначала выберите ID из /jobs, затем введите /job ID.")
            ident = parts[0]
            path = f"{_BASE}/{ident}"
            if path not in self.cache:
                if len(parts) == 1:
                    self.pending = ident
                    return (
                        f"{self.cards[ident]}\nОткрытие расходует дневной лимит Hirify. "
                        f"Подтвердите командой /job {ident} открыть или /job отмена."
                    )
                if previous != ident:
                    raise HirifyError("Сначала посмотрите карточку через /job ID.")
        else:
            raise HirifyError("Неизвестная команда Hirify.")
        if path in self.cache:
            saved = self.cache[path]
            if saved is None:
                raise HirifyError(
                    "Результат запроса неизвестен. Повтор в этом диалоге заблокирован."
                )
            LOG.info("hirify_cache_hit")
            return saved
        if len(self.cache) >= 32:
            raise HirifyError("Достигнут предел запросов Hirify в диалоге.")
        key = credential(HIRIFY, "HIRIFY_AGENT_KEY")
        if not key or not key.isascii() or not key.isprintable():
            raise HirifyError("Для Hirify настройте HIRIFY_AGENT_KEY с правом agent:read.")
        if key in arg:
            raise HirifyError("Уберите ключ из запроса.")
        # Reserve before I/O: a timeout may already have consumed a daily vacancy open.
        self.cache[path] = None
        try:
            data = _get(path, key)
            if key in json.dumps(data, ensure_ascii=False):
                raise HirifyError(_INVALID)
            result = self._detail(ident, data) if ident else self._list(data)
        except HirifyError:
            LOG.warning("hirify_failed")
            raise
        self.cache[path] = result
        return result

    def _list(self, data: object) -> str:
        if not isinstance(data, list):
            raise HirifyError(_INVALID)
        cards = {}
        for item in data[:5]:
            if not isinstance(item, dict):
                raise HirifyError(_INVALID)
            ident = item.get("vacancy_id")
            title = _field(item.get("title"))
            if type(ident) is not int or not 0 < ident < 10**16 or not title:
                raise HirifyError(_INVALID)
            skills = item.get("skills")
            tags = (
                ", ".join(filter(None, (_field(x, 40) for x in skills[:6])))
                if isinstance(skills, list)
                else ""
            )
            cards[str(ident)] = f"{ident}  {title}" + (f" · {tags}" if tags else "")
        self.cards.update(cards)
        LOG.info("hirify_results", extra={"rows": len(cards)})
        return (
            "Hirify · /job ID для просмотра\n" + "\n".join(cards.values())
            if cards
            else "Hirify · вакансий не найдено."
        )

    def _detail(self, ident: str, data: object) -> str:
        if not isinstance(data, dict) or str(data.get("vacancy_id", ident)) != ident:
            raise HirifyError(_INVALID)
        description = _field(data.get("description"), 5000)
        if not description:
            raise HirifyError("Hirify не вернул текст описания в ожидаемом формате.")
        return f"{self.cards[ident]}\n{description}"
