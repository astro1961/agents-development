"""Ollama metadata only. Generation uses the normal Chat Completions transport."""

import json
import os
import time
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any

from .config import LocalConfigError, Model, Profile, apply_model, endpoint, local_url
from .observability import LOG
from .providers import ProviderFailure
from .storage import valid_local_tag

ERRORS = {
    "local_config": (
        "Проверьте имя модели, AGENT_LOCAL_URL, AGENT_LOCAL_MODEL, "
        "AGENT_LOCAL_MAX_TOKENS и привязку AGENT_LOCAL_API_KEY к адресу."
    ),
    "local_unavailable": "Ollama недоступен. Проверьте AGENT_LOCAL_URL и запуск сервера.",
    "local_model_missing": "Модель не установлена. Проверьте /local и выберите /model local:имя.",
    "local_remote": "Эта модель выполняется в облаке. Выберите локальную модель Ollama.",
    "local_no_tools": "Модель не поддерживает инструменты. Выберите другую через /model local:имя.",
    "local_auth": "Сервер отклонил доступ. Проверьте AGENT_LOCAL_API_KEY и адрес сервера.",
    "local_api_error": "Не удалось проверить API Ollama. Нужен доступ к /api/show и /api/tags.",
}


@dataclass(frozen=True)
class Metadata:
    tools: bool | None
    maximum: int | None


def _positive(value: object) -> int | None:
    return value if type(value) is int and 0 < value < 2**31 else None


def _models(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = data.get("models")
    if not isinstance(entries, list):
        raise ProviderFailure("local_api_error")
    result = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("remote_host") or entry.get("remote_model"):
            continue
        name = entry.get("name") or entry.get("model")
        if isinstance(name, str) and valid_local_tag(name):
            result[name] = entry
    return result


class Ollama:
    def __init__(self, model: Model) -> None:
        self.model = model
        self.url = endpoint(local_url(model.base_url or ""))
        self._verified: Metadata | None = None
        self._until = 0.0
        # A separately configured proxy key must never follow a custom profile URL.
        key = os.environ.get("AGENT_LOCAL_API_KEY", "").strip()
        self.key = ""
        if key:
            configured = os.environ.get("AGENT_LOCAL_URL")
            if (
                not configured
                or local_url(configured) != self.url.geturl()
                or not (key.isascii() and key.isprintable())
            ):
                raise LocalConfigError("AGENT_LOCAL_API_KEY")
            self.key = key

    def _request(self, action: str, deadline: float) -> dict[str, Any]:
        start = time.monotonic()
        if start >= deadline:
            raise TimeoutError
        transport = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        conn = transport(self.url.netloc, timeout=deadline - start)
        path = self.url.path.removesuffix("/v1") + "/api/" + action
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        body = json.dumps({"model": self.model.name}).encode() if action == "show" else None
        status = 0
        LOG.info("ollama_probe")
        try:
            conn.request("POST" if body else "GET", path, body, headers)
            if conn.sock:
                conn.sock.settimeout(max(0.001, deadline - time.monotonic()))
            with conn.getresponse() as response:
                status = response.status
                if status in (401, 403):
                    raise ProviderFailure("local_auth")
                if status == 404 and action == "show":
                    raise ProviderFailure("local_model_missing")
                if status != 200:
                    raise ProviderFailure("local_api_error")
                raw = bytearray()
                while len(raw) <= 1048576:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError
                    if conn.sock:
                        conn.sock.settimeout(left)
                    part = response.read1(min(65536, 1048577 - len(raw)))
                    if not part:
                        break
                    raw.extend(part)
                if len(raw) > 1048576:
                    raise ProviderFailure("local_api_error")
                data = json.loads(raw)
                if not isinstance(data, dict) or "error" in data:
                    raise ProviderFailure("local_api_error")
                return data
        except TimeoutError:
            raise
        except (OSError, HTTPException):
            raise ProviderFailure("local_unavailable") from None
        except (ValueError, RecursionError):
            raise ProviderFailure("local_api_error") from None
        finally:
            conn.close()
            LOG.info(
                "ollama_probe_done",
                extra={"status": status, "duration_ms": round((time.monotonic() - start) * 1000)},
            )

    def check(self, deadline: float, *, tools: bool = True) -> Metadata:
        info = self._verified
        if info is None or time.monotonic() >= self._until:
            data = self._request("show", min(deadline, time.monotonic() + 5))
            if data.get("remote_host") or data.get("remote_model"):
                raise ProviderFailure("local_remote")
            details = data.get("model_info", {})
            caps = data.get("capabilities")
            if not isinstance(details, dict) or (caps is None and not details):
                raise ProviderFailure("local_api_error")
            if caps is not None and not (
                isinstance(caps, list) and all(isinstance(c, str) for c in caps)
            ):
                raise ProviderFailure("local_api_error")
            arch = details.get("general.architecture")
            maximum = _positive(details.get(f"{arch}.context_length"))
            info = Metadata(None if caps is None else "tools" in caps, maximum)
            self._verified, self._until = info, time.monotonic() + 30
        if tools and info.tools is False:
            raise ProviderFailure("local_no_tools")
        return info

    def describe(self, last: tuple[int, int] | None) -> tuple[str, str]:
        deadline = time.monotonic() + 5
        name = self.model.name
        lines = [f"Ollama · {name}"]
        try:
            installed = _models(self._request("tags", deadline))
            names = sorted(n for n in installed if not self.key or self.key not in n)
            listing = ", ".join(names[:30]) or "нет локальных моделей"
            if len(names) > 30:
                listing += f" … (ещё {len(names) - 30})"
            lines.append("Установлены: " + listing)
            info = self.check(deadline, tools=False)
            support = "неизвестно" if info.tools is None else "да" if info.tools else "нет"
            lines.append(
                f"Инструменты: {support} · максимум модели: {info.maximum or 'нет данных'}"
            )
            window = None
            try:
                running = _models(self._request("ps", deadline))
                loaded = running.get(name) or running.get(name + ":latest") or {}
                window = _positive(loaded.get("context_length"))
            except (ProviderFailure, TimeoutError):
                LOG.warning("ollama_window_unknown")
            lines.append(
                f"Окно в памяти: {window or 'нет данных'}"
                f" · резерв ответа: {self.model.max_tokens} токенов"
            )
            if window and window <= self.model.max_tokens:
                lines.append("Уменьшите AGENT_LOCAL_MAX_TOKENS или увеличьте окно Ollama.")
            if last:
                prompt, reserve = last
                lines.append(
                    f"Последний вход с резервом: {prompt} + {reserve} = {prompt + reserve} токенов"
                )
                if window and self.model.max_tokens < window < prompt + reserve:
                    lines.append(
                        "Окно мало для резерва. Попробуйте /compact или увеличьте окно Ollama."
                    )
            if info.tools is False:
                raise ProviderFailure("local_no_tools")
            return "ok", "\n".join(lines)
        except ProviderFailure as exc:
            return exc.status, "\n".join([*lines, ERRORS[exc.status]])


def diagnose(profile: Profile, last: tuple[int, int] | None = None) -> tuple[str, str]:
    try:
        model = profile.model if profile.model.ollama else apply_model(profile, "local").model
        return Ollama(model).describe(last)
    except LocalConfigError:
        return "local_config", ERRORS["local_config"]
    except TimeoutError:
        return "timeout", "Ollama не ответил за 5 секунд. Проверьте доступ к серверу."
