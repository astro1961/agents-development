"""Load and validate models registry and agent profile. Missing permissions never grant access."""

import hashlib
import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import MappingProxyType
from urllib.parse import SplitResult, urlsplit

from .storage import read_builtin_text, read_md, valid_local_tag

DEFAULT_PROFILE = Path(__file__).with_name("agent.toml")
MODELS_FILE = Path(__file__).with_name("models.toml")
_PROVIDERS = ("demo", "openai_chat", "openai_compatible")
_PROTOCOLS = ("demo", "openai_chat", "cloudflare_run", "gemini_interactions")
_IMAGE_PROTOCOLS = ("cloudflare_run", "gemini_interactions")
_THINKING_STYLES = ("reasoning_effort", "chat_template")
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_KEY_RE = re.compile(r"[a-z0-9_-]{1,32}")
_KEY_FILE_RE = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\*?")
_ASPECT_RATIO_RE = re.compile(r"[1-9][0-9]*:[1-9][0-9]*")


def endpoint(base_url: str) -> SplitResult:
    if (
        not isinstance(base_url, str)
        or not base_url.isascii()
        or not base_url.isprintable()
        or re.search(r"[\s\\?#]", base_url)
    ):
        raise ValueError("base_url")
    url = urlsplit(base_url)
    if (
        not url.hostname
        or url.username is not None
        or url.port == 0
        or url.scheme not in ("http", "https")
        or (url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"))
    ):
        raise ValueError("base_url")
    return url


@dataclass(frozen=True)
class Model:
    name: str
    max_tokens: int = 2048
    temperature: float | None = None
    thinking: str | bool | None = None
    final_thinking: str | bool | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    ollama: bool = False
    account_id_env: str | None = None
    thinking_style: str = "reasoning_effort"
    single_tool_call: bool = False
    thought_signature: bool = False
    numeric_workaround: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not self.name.isprintable():
            raise ValueError("name")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 200_000:
            raise ValueError("max_tokens")
        if self.temperature is not None and (
            type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature")
        for level in (self.thinking, self.final_thinking):
            if (
                level is not None
                and type(level) is not bool
                and level not in ("auto", "off", "low", "medium", "high")
            ):
                raise ValueError("thinking")
        if type(self.ollama) is not bool or (
            self.ollama
            and (not self.base_url or self.api_key_env or not valid_local_tag(self.name))
        ):
            raise ValueError("ollama")
        if self.base_url is not None:
            endpoint(self.base_url)
        for env_name in (self.api_key_env, self.account_id_env):
            if env_name is not None and (
                not isinstance(env_name, str) or not _ENV_NAME_RE.fullmatch(env_name)
            ):
                raise ValueError("api_key_env")
        if self.thinking_style not in _THINKING_STYLES:
            raise ValueError("thinking_style")
        for flag in (self.single_tool_call, self.thought_signature, self.numeric_workaround):
            if type(flag) is not bool:
                raise ValueError("provider_flag")


@dataclass(frozen=True)
class ProviderConfig:
    key: str
    protocol: str = "openai_chat"
    base_url: str | None = None
    api_key_env: str | None = None
    key_file: str | None = None
    account_id_env: str | None = None
    thinking_style: str = "reasoning_effort"
    single_tool_call: bool = False
    thought_signature: bool = False
    numeric_workaround: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not _KEY_RE.fullmatch(self.key):
            raise ValueError("provider key")
        if self.protocol not in _PROTOCOLS:
            raise ValueError("protocol")
        if self.protocol == "demo":
            if (
                self.base_url is not None
                or self.api_key_env is not None
                or self.key_file is not None
            ):
                raise ValueError("demo provider")
        else:
            if not isinstance(self.base_url, str):
                raise ValueError("base_url")
            endpoint(self.base_url)
            stripped = self.base_url.replace("{account_id}", "")
            if "{" in stripped or "}" in stripped:
                raise ValueError("base_url")
            if "{account_id}" in self.base_url and not self.account_id_env:
                raise ValueError("account_id_env")
        for env_name in (self.api_key_env, self.account_id_env):
            if env_name is not None and (
                not isinstance(env_name, str) or not _ENV_NAME_RE.fullmatch(env_name)
            ):
                raise ValueError("api_key_env")
        if self.key_file is not None:
            if (
                not isinstance(self.key_file, str)
                or not _KEY_FILE_RE.fullmatch(self.key_file)
                or any(part in {".", ".."} for part in self.key_file.rstrip("*").split("/"))
            ):
                raise ValueError("key_file")
        if self.thinking_style not in _THINKING_STYLES:
            raise ValueError("thinking_style")
        for flag in (self.single_tool_call, self.thought_signature, self.numeric_workaround):
            if type(flag) is not bool:
                raise ValueError("provider_flag")


_ImageParamValue = str | int | float | bool


@dataclass(frozen=True)
class ImageModelConfig:
    key: str
    provider: str
    protocol: str
    name: str
    free: bool
    aspect_ratios: tuple[str, ...]
    params: Mapping[str, _ImageParamValue] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not _KEY_RE.fullmatch(self.key):
            raise ValueError("image model key")
        if not isinstance(self.provider, str) or not _KEY_RE.fullmatch(self.provider):
            raise ValueError("image model provider")
        if self.protocol not in _IMAGE_PROTOCOLS:
            raise ValueError("image model protocol")
        if not isinstance(self.name, str) or not self.name.strip() or not self.name.isprintable():
            raise ValueError("image model name")
        if type(self.free) is not bool:
            raise ValueError("image model free")
        if (
            not self.aspect_ratios
            or any(
                not isinstance(ratio, str) or not _ASPECT_RATIO_RE.fullmatch(ratio)
                for ratio in self.aspect_ratios
            )
            or len(set(self.aspect_ratios)) != len(self.aspect_ratios)
        ):
            raise ValueError("aspect_ratios")
        if not isinstance(self.params, Mapping):
            raise ValueError("image model params")
        clean: dict[str, _ImageParamValue] = {}
        for k, v in self.params.items():
            if not isinstance(k, str) or not _ENV_NAME_RE.fullmatch(k) or k == "prompt":
                raise ValueError("image model params")
            if isinstance(v, bool) or type(v) is int:
                clean[k] = v
            elif type(v) is float and math.isfinite(v):
                clean[k] = v
            elif isinstance(v, str) and v.isprintable():
                clean[k] = v
            else:
                raise ValueError("image model params")
        object.__setattr__(self, "params", MappingProxyType(clean))


@dataclass(frozen=True)
class RegistryDefaults:
    chat_model: str
    image_model: str


@dataclass(frozen=True)
class ModelPreset:
    key: str
    provider: str
    model: Model
    provider_id: str = ""
    image_model: str | None = None


@dataclass(frozen=True)
class ModelRegistry:
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelPreset]
    image_models: dict[str, ImageModelConfig]
    defaults: RegistryDefaults


_MODEL_FIELDS = frozenset(field.name for field in fields(Model))

_LIMIT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_steps": (1, 100),
    "max_tool_calls": (0, 100),
    "timeout_seconds": (1, 3600),
    "max_result_chars": (1, 500_000),
    "history_turns": (0, 100),
    "history_chars": (0, 500_000),
    "argument_retries": (0, 10),
    "context_chars": (1, 2_000_000),
    "max_total_tokens": (0, 10_000_000),
}


@dataclass(frozen=True)
class Limits:
    max_steps: int = 4
    max_tool_calls: int = 2
    timeout_seconds: int = 15
    max_result_chars: int = 4000
    history_turns: int = 4
    history_chars: int = 0
    argument_retries: int = 0
    context_chars: int = 64000
    max_total_tokens: int = 0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            minimum, maximum = _LIMIT_BOUNDS[item.name]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(item.name)
        if 0 < self.history_chars < 512:
            raise ValueError("history_chars")


@dataclass(frozen=True)
class Profile:
    instructions: str
    tools: frozenset[str]
    limits: Limits
    provider: str = "demo"
    toolsets: tuple[str, ...] = ()
    profile_id: str = "agent"
    sessions: bool = False
    model: Model = Model(name="demo")
    confirm_tools: frozenset[str] = frozenset()
    workspace: Path | None = None
    model_key: str = ""
    base_model: Model | None = None

    def with_model(self, provider: str, model: Model, key: str) -> "Profile":
        # A small local output cap belongs to this preset, not to the next one.
        base = self.base_model or self.model
        selected = replace(
            model,
            max_tokens=min(base.max_tokens, model.max_tokens),
        )
        return replace(self, provider=provider, model=selected, model_key=key, base_model=base)


def _validate_provider_model(provider: str, model_data: dict[str, object]) -> Model:
    if provider == "demo" and "name" not in model_data:
        model_data = {"name": "demo", **model_data}
    is_remote = provider in ("openai_chat", "openai_compatible")
    if (
        provider not in _PROVIDERS
        or "name" not in model_data
        or model_data.keys() - _MODEL_FIELDS
        or (is_remote and not {"base_url", "name"} <= model_data.keys())
        or (not is_remote and {"base_url", "api_key_env"} & model_data.keys())
    ):
        raise ValueError("Invalid model config")
    return Model(**model_data)  # type: ignore[arg-type]


def _read_config_text(path: Path, limit: int) -> str:
    pkg_dir = DEFAULT_PROFILE.parent.resolve()
    try:
        if path.resolve().parent == pkg_dir and not path.is_symlink():
            return read_builtin_text(path, limit)
    except OSError:
        pass
    return read_md(path, limit)


_PROVIDER_FIELDS = frozenset(field.name for field in fields(ProviderConfig) if field.name != "key")
_REGISTRY_MODEL_FIELDS = frozenset(
    {
        "provider",
        "name",
        "max_tokens",
        "temperature",
        "thinking",
        "final_thinking",
        "ollama",
        "image_model",
    }
)
_IMAGE_MODEL_REQUIRED = frozenset({"provider", "protocol", "name", "free", "aspect_ratios"})
_IMAGE_MODEL_FIELDS = _IMAGE_MODEL_REQUIRED | {"params"}


def load_registry(path: Path | None = None) -> ModelRegistry:
    raw = _read_config_text(MODELS_FILE if path is None else path, 32000)
    if not raw:
        raise ValueError("Invalid models registry")
    data = tomllib.loads(raw)
    if not {"defaults", "providers", "models"} <= data.keys() or data.keys() - {
        "defaults",
        "providers",
        "models",
        "image_models",
    }:
        raise ValueError("Invalid models registry")

    providers_table = data.get("providers")
    models_table = data.get("models")
    image_table = data.get("image_models", {})
    defaults_table = data.get("defaults")
    if (
        not isinstance(providers_table, dict)
        or not providers_table
        or not isinstance(models_table, dict)
        or not models_table
        or not isinstance(image_table, dict)
        or not isinstance(defaults_table, dict)
        or defaults_table.keys() != {"chat_model", "image_model"}
    ):
        raise ValueError("Invalid models registry")

    providers: dict[str, ProviderConfig] = {}
    for key, entry in providers_table.items():
        if not isinstance(entry, dict) or entry.keys() - _PROVIDER_FIELDS:
            raise ValueError("Invalid provider config")
        providers[key] = ProviderConfig(key=key, **entry)

    image_models: dict[str, ImageModelConfig] = {}
    for key, entry in image_table.items():
        if (
            not isinstance(entry, dict)
            or not _IMAGE_MODEL_REQUIRED <= entry.keys()
            or entry.keys() - _IMAGE_MODEL_FIELDS
        ):
            raise ValueError("Invalid image model config")
        ratios = entry.get("aspect_ratios")
        params = entry.get("params", {})
        if not isinstance(ratios, list) or not isinstance(params, dict):
            raise ValueError("Invalid image model config")
        cfg = ImageModelConfig(
            key=key,
            provider=entry["provider"],
            protocol=entry["protocol"],
            name=entry["name"],
            free=entry["free"],
            aspect_ratios=tuple(ratios),
            params=params,
        )
        if cfg.provider not in providers:
            raise ValueError("Unknown image model provider")
        image_models[key] = cfg

    presets: dict[str, ModelPreset] = {}
    for key, entry in models_table.items():
        if (
            not _KEY_RE.fullmatch(key)
            or not isinstance(entry, dict)
            or entry.keys() - _REGISTRY_MODEL_FIELDS
            or "provider" not in entry
            or "name" not in entry
        ):
            raise ValueError("Invalid model preset")
        provider_id = entry["provider"]
        if not isinstance(provider_id, str) or provider_id not in providers:
            raise ValueError("Unknown model provider")
        prov = providers[provider_id]
        if prov.protocol not in ("demo", "openai_chat"):
            raise ValueError("Unsupported chat protocol")
        image_model = entry.get("image_model")
        if image_model is not None and (
            not isinstance(image_model, str) or image_model not in image_models
        ):
            raise ValueError("Unknown image model")
        model_fields: dict[str, object] = {
            k: v for k, v in entry.items() if k not in {"provider", "image_model"}
        }
        model_fields.update(
            account_id_env=prov.account_id_env,
            thinking_style=prov.thinking_style,
            single_tool_call=prov.single_tool_call,
            thought_signature=prov.thought_signature,
            numeric_workaround=prov.numeric_workaround,
        )
        if prov.protocol == "demo":
            transport = "demo"
        else:
            transport = "openai_chat"
            model_fields["base_url"] = prov.base_url
            if prov.api_key_env is not None:
                model_fields["api_key_env"] = prov.api_key_env
        presets[key] = ModelPreset(
            key,
            transport,
            _validate_provider_model(transport, model_fields),
            provider_id=provider_id,
            image_model=image_model,
        )

    chat_default = defaults_table["chat_model"]
    image_default = defaults_table["image_model"]
    if (
        not isinstance(chat_default, str)
        or chat_default not in presets
        or not isinstance(image_default, str)
        or (image_default and image_default not in image_models)
        or (image_models and not image_default)
    ):
        raise ValueError("Invalid registry defaults")
    return ModelRegistry(
        providers=providers,
        models=presets,
        image_models=image_models,
        defaults=RegistryDefaults(chat_model=chat_default, image_model=image_default),
    )


def load_models(path: Path | None = None) -> dict[str, ModelPreset]:
    return load_registry(path).models


class LocalConfigError(ValueError):
    """An invalid local override must never switch the user to a cloud preset."""


def local_url(raw: str) -> str:
    try:
        url = endpoint(raw)
    except ValueError:
        raise LocalConfigError("AGENT_LOCAL_URL") from None
    path = url.path.rstrip("/")
    if (
        not re.fullmatch(r"(?:/[a-zA-Z0-9_.-]+)*", path)
        or set(path.split("/")) & {".", ".."}
        or (url.hostname or "").rstrip(".").split(".")[-2:] == ["ollama", "com"]
    ):
        raise LocalConfigError("AGENT_LOCAL_URL")
    return url._replace(path=path.removesuffix("/v1") + "/v1").geturl()


def model_preset(name: str, *, path: Path | None = None) -> ModelPreset:
    registry = load_registry(path)
    presets = registry.models
    if name == "default":
        name = registry.defaults.chat_model
    key, sep, tag = name.partition(":")
    preset = presets.get(key)
    if preset is None or (sep and (key != "local" or not preset.model.ollama)):
        raise ValueError("Unknown model preset")
    if key != "local" or not preset.model.ollama:
        return preset
    model = preset.model
    raw = os.environ.get("AGENT_LOCAL_URL", model.base_url or "")
    url = local_url(raw)
    selected = tag if sep else os.environ.get("AGENT_LOCAL_MODEL", model.name)
    if not valid_local_tag(selected):
        raise LocalConfigError("AGENT_LOCAL_MODEL")
    reserve = os.environ.get("AGENT_LOCAL_MAX_TOKENS", str(model.max_tokens))
    if not re.fullmatch(r"[1-9][0-9]{0,5}", reserve) or int(reserve) > model.max_tokens:
        raise LocalConfigError("AGENT_LOCAL_MAX_TOKENS")
    return replace(
        preset, model=replace(model, name=selected, base_url=url, max_tokens=int(reserve))
    )


def apply_model(profile: Profile, name: str, *, models_path: Path | None = None) -> Profile:
    preset = model_preset(name, path=models_path)
    return profile.with_model(preset.provider, preset.model, preset.key)


def demo_profile() -> Profile:
    return Profile(
        instructions="Отвечай кратко. Используй только разрешённые инструменты.",
        tools=frozenset({"calculate", "search_demo_jobs"}),
        limits=Limits(),
        provider="demo",
        toolsets=(),
        profile_id="demo",
        sessions=False,
        model=Model(name="demo"),
        model_key="demo",
    )


def _profile_id(path: Path) -> str:
    resolved = path.resolve()
    slug = re.sub("[^a-zA-Z0-9_-]", "_", resolved.stem)[:60]
    if resolved.parent == DEFAULT_PROFILE.parent.resolve():
        return slug
    digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
    return f"{slug}-{digest}"


def load_profile(
    path: Path = DEFAULT_PROFILE,
    *,
    model: str | None = None,
    models_path: Path | None = None,
) -> Profile:
    raw = _read_config_text(path, 32000)
    if not raw:
        raise ValueError("Invalid profile")
    data = tomllib.loads(raw)
    instructions = data.get("instructions")
    names = data.get("tools")
    groups = data.get("toolsets", [])
    confirm = data.get("confirm_tools", [])
    sessions = data.get("sessions", False)
    limits = data.get("limits", {})
    raw_model = data.get("model")
    raw_provider = data.get("provider")

    if (
        data.keys()
        - {
            "instructions",
            "tools",
            "limits",
            "provider",
            "toolsets",
            "sessions",
            "model",
            "confirm_tools",
        }
        or not isinstance(confirm, list)
        or any(not isinstance(t, str) or not t for t in confirm)
        or len(set(confirm)) != len(confirm)
        or type(sessions) is not bool
        or not isinstance(groups, list)
        or any(not isinstance(g, str) or not g for g in groups)
        or len(set(groups)) != len(groups)
        or not isinstance(instructions, str)
        or not instructions.strip()
        or not isinstance(names, list)
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
        or not isinstance(limits, dict)
        or limits.keys() - {field.name for field in fields(Limits)}
    ):
        raise ValueError("Invalid profile")

    if isinstance(raw_model, str):
        if raw_provider is not None:
            raise ValueError("Invalid profile")
        preset = model_preset(raw_model, path=models_path)
        provider, model_obj, model_key = preset.provider, preset.model, preset.key
    else:
        provider = raw_provider if raw_provider is not None else "demo"
        model_dict = raw_model if raw_model is not None else {}
        if not isinstance(provider, str) or not isinstance(model_dict, dict):
            raise ValueError("Invalid profile")
        model_obj = _validate_provider_model(provider, model_dict)
        model_key = "demo" if provider == "demo" else ""

    profile = Profile(
        instructions=instructions,
        tools=frozenset(names),
        limits=Limits(**limits),
        provider=provider,
        toolsets=tuple(groups),
        profile_id=_profile_id(path),
        sessions=sessions,
        model=model_obj,
        confirm_tools=frozenset(confirm),
        model_key=model_key,
    )
    return apply_model(profile, model, models_path=models_path) if model else profile
