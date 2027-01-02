"""Stateless text-to-image requests. Fixed endpoints, no redirects or automatic retries."""

import base64
import json
import re
import time
from http.client import HTTPException, HTTPSConnection

from .config import ImageModelConfig, ProviderConfig, endpoint, load_registry
from .credentials import credential
from .files import MAX_IMAGE_BYTES
from .observability import LOG
from .storage import has_secret, load_settings
from .tools import Arguments, InvalidArguments, RejectedArguments, text_arg

MAX_RESPONSE = 8 * 1024 * 1024


class GenerationError(Exception):
    """Public explanation, never includes URLs, response bodies or credentials."""


def is_configured(model_key: str) -> bool:
    registry = load_registry()
    img = registry.image_models.get(model_key)
    if img is None:
        return False
    prov = registry.providers.get(img.provider)
    if prov is None or not prov.base_url:
        return False
    if img.protocol == "cloudflare_run":
        account = credential(prov.base_url, prov.account_id_env) if prov.account_id_env else ""
        token = credential(prov.base_url, prov.api_key_env) if prov.api_key_env else ""
        return bool(re.fullmatch("[a-fA-F0-9]{32}", account) and token)
    if img.protocol == "gemini_interactions":
        key = credential(prov.base_url, prov.api_key_env) if prov.api_key_env else ""
        return bool(key)
    return False


def available_image_models() -> tuple[str, ...]:
    registry = load_registry()
    return tuple(key for key in registry.image_models if is_configured(key))


def resolve_image_model(
    *,
    settings_image_model: str | None = None,
    chat_model_key: str = "",
) -> str | None:
    """Resolve active image model: settings -> chat preset (free only) -> defaults (free only)."""
    registry = load_registry()
    if settings_image_model and settings_image_model != "auto":
        if settings_image_model in registry.image_models and is_configured(settings_image_model):
            return settings_image_model
        return None
    preset = registry.models.get(chat_model_key)
    if preset and preset.image_model:
        img = registry.image_models.get(preset.image_model)
        if img and img.free and is_configured(img.key):
            return img.key
    default_key = registry.defaults.image_model
    default_img = registry.image_models.get(default_key)
    if default_img and default_img.free and is_configured(default_key):
        return default_key
    return None


def resolve_for_profile(profile_id: str, chat_model_key: str = "") -> str | None:
    setting = load_settings(profile_id).get("image_model")
    return resolve_image_model(
        settings_image_model=setting if isinstance(setting, str) else None,
        chat_model_key=chat_model_key,
    )


def image_unavailable_reason(
    profile_id: str, chat_model_key: str = "", *, magick_ok: bool = True
) -> str:
    """Return a concise explanation if image_generate is unavailable, or '' when ready."""
    if not magick_ok:
        return "не найдена утилита magick (ImageMagick 7)"
    setting = load_settings(profile_id).get("image_model")
    explicit = setting if isinstance(setting, str) and setting != "auto" else None
    if (
        resolve_image_model(settings_image_model=explicit, chat_model_key=chat_model_key)
        is not None
    ):
        return ""
    if explicit:
        return f"для выбранной модели «{explicit}» нет ключа; проверьте ключи или /image-model auto"
    registry = load_registry()
    paid = [
        key for key, cfg in registry.image_models.items() if not cfg.free and is_configured(key)
    ]
    if paid:
        cmds = ", ".join(f"/image-model {key}" for key in paid)
        return f"платная модель не выбирается автоматически; включить: {cmds}"
    return "нет настроенных ключей для моделей изображений"


def validate_prompt(args: Arguments) -> tuple[str, str, str]:
    prompt = text_arg(args, "prompt")
    if has_secret(prompt):
        raise RejectedArguments
    if (
        not prompt.strip()
        or len(prompt) > 2048
        or any(ch != "\n" and not ch.isprintable() for ch in prompt)
    ):
        raise InvalidArguments("Нужно описание длиной 1–2048 символов без управляющих символов")
    registry = load_registry()
    provider = text_arg(args, "provider", registry.defaults.image_model)
    img = registry.image_models.get(provider)
    if img is None:
        raise InvalidArguments("Неизвестная модель генерации изображений")
    aspect_ratio = text_arg(args, "aspect_ratio").strip()
    if aspect_ratio and aspect_ratio not in img.aspect_ratios:
        allowed = ", ".join(img.aspect_ratios)
        raise InvalidArguments(
            f"Неподдерживаемое соотношение сторон для {provider}. Допустимо: {allowed}"
        )
    return provider, prompt, aspect_ratio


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
    img: ImageModelConfig, prov: ProviderConfig, prompt: str, aspect_ratio: str = ""
) -> tuple[str, str, dict[str, str], dict[str, object]]:
    base_url = prov.base_url or ""
    host = _https_host(base_url)
    if img.protocol == "cloudflare_run":
        account = credential(base_url, prov.account_id_env) if prov.account_id_env else ""
        token = credential(base_url, prov.api_key_env) if prov.api_key_env else ""
        if not re.fullmatch("[a-fA-F0-9]{32}", account) or not token:
            raise GenerationError("Провайдер генерации изображений не настроен.")
        body: dict[str, object] = {**img.params, "prompt": prompt}
        if aspect_ratio and aspect_ratio != "1:1":
            body["aspect_ratio"] = aspect_ratio
        return (
            host,
            f"/client/v4/accounts/{account}/ai/run/{img.name}",
            {"Authorization": "Bearer " + token},
            body,
        )
    if img.protocol == "gemini_interactions":
        key = credential(base_url, prov.api_key_env) if prov.api_key_env else ""
        if not key:
            raise GenerationError("Провайдер генерации изображений не настроен.")
        response_format: dict[str, object] = {"type": "image", "mime_type": "image/png"}
        if aspect_ratio:
            response_format["aspect_ratio"] = aspect_ratio
        return (
            host,
            "/v1beta/interactions",
            {"x-goog-api-key": key},
            {
                "model": img.name,
                "store": False,
                "input": [{"type": "text", "text": prompt}],
                "response_format": response_format,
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
            images = [
                block["data"]
                for step in payload["steps"]
                if isinstance(step, dict) and step.get("type") == "model_output"
                for block in step["content"]
                if isinstance(block, dict) and block.get("type") == "image"
            ]
            if not images:
                raise ValueError
            encoded = images[-1]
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
    model_key, prompt, aspect_ratio = validate_prompt(args)
    img, prov = _resolve_entry(model_key)
    host, path, headers, body = _request(img, prov, prompt, aspect_ratio)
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
