"""Stateless text-to-image requests. Fixed endpoints, no redirects or automatic retries."""

import base64
import json
import os
import re
import time
from http.client import HTTPException, HTTPSConnection

from .config import load_registry
from .credentials import credential
from .files import MAX_IMAGE_BYTES
from .observability import LOG
from .storage import has_secret
from .tools import Arguments, InvalidArguments, RejectedArguments, text_arg

MODELS = {
    "cloudflare": "@cf/black-forest-labs/flux-1-schnell",
    "gemini": "gemini-3.1-flash-image",
}
MAX_RESPONSE = 8 * 1024 * 1024


class GenerationError(Exception):
    """Public explanation, never includes URLs, response bodies or credentials."""


def providers() -> tuple[str, ...]:
    return (
        ("cloudflare", "gemini")
        if os.environ.get("AGENT_GEMINI_IMAGES") == "1"
        else ("cloudflare",)
    )


def validate_prompt(args: Arguments) -> tuple[str, str]:
    provider = text_arg(args, "provider", "cloudflare")
    prompt = text_arg(args, "prompt")
    if provider not in providers():
        raise InvalidArguments("Провайдер генерации отключён")
    if has_secret(prompt):
        raise RejectedArguments
    if not prompt.strip() or not prompt.isprintable() or len(prompt) > 2048:
        raise InvalidArguments("Нужно однострочное описание длиной 1–2048 символов")
    return provider, prompt


def _request(provider: str, prompt: str) -> tuple[str, str, dict[str, str], dict[str, object]]:
    model = MODELS[provider]
    if provider == "cloudflare":
        prov = load_registry().providers["cloudflare"]
        account = credential(prov.base_url or "", prov.account_id_env or "")
        token = credential(prov.base_url or "", prov.api_key_env or "")
        if not re.fullmatch("[a-fA-F0-9]{32}", account) or not token:
            raise GenerationError("Cloudflare Workers AI не настроен.")
        return (
            "api.cloudflare.com",
            f"/client/v4/accounts/{account}/ai/run/{model}",
            {"Authorization": "Bearer " + token},
            {"prompt": prompt, "steps": 4},
        )
    prov = load_registry().providers["gemini"]
    key = credential(prov.base_url or "", prov.api_key_env or "")
    if not key:
        raise GenerationError("Gemini для генерации изображений не настроен.")
    return (
        "generativelanguage.googleapis.com",
        "/v1beta/interactions",
        {"x-goog-api-key": key},
        {
            "model": model,
            "store": False,
            "input": [{"type": "text", "text": prompt}],
            "response_format": {"type": "image", "mime_type": "image/png"},
        },
    )


def _decode(provider: str, raw: bytes) -> bytes:
    try:
        payload = json.loads(raw)
        if provider == "cloudflare":
            if payload.get("success") is not True:
                raise ValueError
            encoded = payload["result"]["image"]
        else:
            encoded = next(
                block["data"]
                for step in payload["steps"]
                if step.get("type") == "model_output"
                for block in step["content"]
                if block.get("type") == "image"
            )
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError
        data = base64.b64decode(encoded, validate=True)
        if not 0 < len(data) <= MAX_IMAGE_BYTES:
            raise ValueError
        return data
    except (ValueError, AttributeError, TypeError, KeyError, StopIteration, RecursionError):
        raise GenerationError("Провайдер не вернул пригодное изображение до 5 МиБ.") from None


def generate(args: Arguments, deadline: float) -> bytes:
    provider, prompt = validate_prompt(args)
    host, path, headers, body = _request(provider, prompt)
    start = time.monotonic()
    deadline = min(deadline, start + 90)

    def left() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError
        return value

    status = 0
    conn = HTTPSConnection(host, timeout=left())
    LOG.info("image_request", extra={"model": MODELS[provider]})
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
                    return _decode(provider, bytes(raw))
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
                "model": MODELS[provider],
                "status": status,
                "duration_ms": int((time.monotonic() - start) * 1000),
            },
        )
