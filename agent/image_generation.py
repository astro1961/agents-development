"""Stateless text-to-image requests. Fixed endpoints, no redirects or automatic retries."""

import base64
import json
import os
import re
import time
from http.client import HTTPException, HTTPSConnection

from .config import ImageModelConfig, ProviderConfig, endpoint, load_registry
from .credentials import credential
from .files import MAX_IMAGE_BYTES
from .observability import LOG
from .storage import has_secret
from .tools import Arguments, InvalidArguments, RejectedArguments, text_arg

MAX_RESPONSE = 8 * 1024 * 1024


class GenerationError(Exception):
    """Public explanation, never includes URLs, response bodies or credentials."""


def providers() -> tuple[str, ...]:
    registry = load_registry()
    allow_paid = os.environ.get("AGENT_GEMINI_IMAGES") == "1"
    return tuple(key for key, cfg in registry.image_models.items() if cfg.free or allow_paid)


def validate_prompt(args: Arguments) -> tuple[str, str]:
    registry = load_registry()
    provider = text_arg(args, "provider", registry.defaults.image_model)
    prompt = text_arg(args, "prompt")
    if provider not in providers():
        raise InvalidArguments("Провайдер генерации отключён")
    if has_secret(prompt):
        raise RejectedArguments
    if not prompt.strip() or not prompt.isprintable() or len(prompt) > 2048:
        raise InvalidArguments("Нужно однострочное описание длиной 1–2048 символов")
    return provider, prompt


def _resolve_entry(model_key: str) -> tuple[ImageModelConfig, ProviderConfig]:
    registry = load_registry()
    img = registry.image_models.get(model_key)
    if img is None:
        raise GenerationError("Неизвестная модель генерации изображений.")
    prov = registry.providers.get(img.provider)
    if prov is None or not prov.base_url:
        raise GenerationError("Провайдер генерации изображений не настроен.")
    return img, prov


def _https_host(base_url: str) -> str:
    url = endpoint(base_url)
    if url.scheme != "https" or not url.hostname:
        raise GenerationError("Провайдер генерации изображений требует HTTPS.")
    return url.netloc


def _request(
    img: ImageModelConfig, prov: ProviderConfig, prompt: str
) -> tuple[str, str, dict[str, str], dict[str, object]]:
    base_url = prov.base_url or ""
    host = _https_host(base_url)
    if img.protocol == "cloudflare_run":
        account = credential(base_url, prov.account_id_env) if prov.account_id_env else ""
        token = credential(base_url, prov.api_key_env) if prov.api_key_env else ""
        if not re.fullmatch("[a-fA-F0-9]{32}", account) or not token:
            raise GenerationError("Провайдер генерации изображений не настроен.")
        return (
            host,
            f"/client/v4/accounts/{account}/ai/run/{img.name}",
            {"Authorization": "Bearer " + token},
            {"prompt": prompt, "steps": 4},
        )
    if img.protocol == "gemini_interactions":
        key = credential(base_url, prov.api_key_env) if prov.api_key_env else ""
        if not key:
            raise GenerationError("Провайдер генерации изображений не настроен.")
        return (
            host,
            "/v1beta/interactions",
            {"x-goog-api-key": key},
            {
                "model": img.name,
                "store": False,
                "input": [{"type": "text", "text": prompt}],
                "response_format": {"type": "image", "mime_type": "image/png"},
            },
        )
    raise GenerationError("Неподдерживаемый протокол генерации изображений.")


def _decode(protocol: str, raw: bytes) -> bytes:
    try:
        payload = json.loads(raw)
        if protocol == "cloudflare_run":
            if payload.get("success") is not True:
                raise ValueError
            encoded = payload["result"]["image"]
        elif protocol == "gemini_interactions":
            encoded = next(
                block["data"]
                for step in payload["steps"]
                if step.get("type") == "model_output"
                for block in step["content"]
                if block.get("type") == "image"
            )
        else:
            raise ValueError
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError
        data = base64.b64decode(encoded, validate=True)
        if not 0 < len(data) <= MAX_IMAGE_BYTES:
            raise ValueError
        return data
    except (ValueError, AttributeError, TypeError, KeyError, StopIteration, RecursionError):
        raise GenerationError("Провайдер не вернул пригодное изображение до 5 МиБ.") from None


def generate(args: Arguments, deadline: float) -> bytes:
    model_key, prompt = validate_prompt(args)
    img, prov = _resolve_entry(model_key)
    host, path, headers, body = _request(img, prov, prompt)
    start = time.monotonic()
    deadline = min(deadline, start + 90)

    def left() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError
        return value

    status = 0
    conn = HTTPSConnection(host, timeout=left())
    LOG.info("image_request", extra={"model": img.name})
    try:
        headers["Content-Type"] = "application/json"
        conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode("utf-8"), headers)
        sock = conn.sock
        if sock:
            sock.settimeout(left())
        with conn.getresponse() as response:
            status = response.status
            if status in {401, 403}:
                raise GenerationError("Нет доступа к модели изображений. Проверьте права ключа.")
            if status in {402, 429}:
                raise GenerationError("Квота или тариф не позволяют создать изображение.")
            if status != 200:
                raise GenerationError(f"Запрос изображения отклонён (HTTP {status}).")
            if response.length is not None and response.length > MAX_RESPONSE:
                raise GenerationError("Ответ генератора превышает 8 МиБ.")
            raw = bytearray()
            while len(raw) <= MAX_RESPONSE:
                if sock:
                    sock.settimeout(left())
                chunk = response.read1(min(65536, MAX_RESPONSE + 1 - len(raw)))
                if not chunk:
                    return _decode(img.protocol, bytes(raw))
                raw.extend(chunk)
            raise GenerationError("Ответ генератора превышает 8 МиБ.")
    except TimeoutError:
        raise GenerationError(
            "Истекло время ответа генератора. Проверьте квоту перед повтором."
        ) from None
    except (HTTPException, OSError, ValueError):
        raise GenerationError("Не удалось получить изображение от провайдера.") from None
    finally:
        conn.close()
        LOG.info(
            "image_request_finished",
            extra={
                "model": img.name,
                "status": status,
                "duration_ms": int((time.monotonic() - start) * 1000),
            },
        )
