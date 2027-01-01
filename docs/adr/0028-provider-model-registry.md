# ADR-0028: Единый реестр провайдеров, моделей и генераторов изображений

**Статус:** Принято
**Дата:** 2027-01-02

## Контекст

Ранее имена моделей (`DEFAULT_MODEL`, `MODEL`, словарь `MODELS` для изображений), адреса провайдеров (`NVIDIA`, `ALIBABA`, `CLOUDFLARE`, `GEMINI`), таблица файлов ключей `_FILES`, отдельный класс `NVIDIAProvider` и обходные проверки по имени модели/хосту (`@cf/meta/llama-...`, `api.cloudflare.com`, URL Gemini) были зашиты в Python-код `agent/`. Из-за этого:

- переименование модели или добавление нового OpenAI-совместимого провайдера требовало правок кода;
- генератор изображений выбирался несогласованно между превью подтверждения, `operation_key` и сетевым выполнением, а опция Gemini управлялась отдельной переменной `AGENT_GEMINI_IMAGES`;
- интерактивный чат и одноразовый CLI использовали разные построители провайдера (включая скрытое чтение `~/.hermes/.env`).

## Решение

1. **Единый реестр `agent/models.toml`.** Все данные провайдеров и моделей живут только в четырёх секциях:
   - `[defaults]` — `chat_model` и `image_model` по умолчанию (в `agent/agent.toml` указано `model = "default"`);
   - `[providers.<id>]` — `base_url`, `api_key_env`, `key_file`, `account_id_env`, `protocol` и флаги особенностей протокола (`thinking_style`, `single_tool_call`, `thought_signature`, `numeric_workaround`);
   - `[models.<id>]` — ссылка `provider`, имя модели `name`, параметры генерации и опциональная `image_model`;
   - `[image_models.<id>]` — ссылка `provider`, `protocol` (`cloudflare_run`, `gemini_interactions`), `name`, флаг `free` и список `aspect_ratios`.
2. **Только протоколы в коде.** В `agent/**/*.py` допускаются только типы протоколов (`demo`, `openai_chat`, `cloudflare_run`, `gemini_interactions`). Удалены `DEFAULT_MODEL`, `MODEL`, `NVIDIAProvider`, тип `provider = "nvidia"`, словарь `MODELS` и `AGENT_GEMINI_IMAGES`. Поле `Model.name` обязательно.
3. **Привязка ключей из встроенного реестра.** `agent/credentials.py` строит карту файлов `AGENT_ENV_DIR` и защищённых переменных (`_RESERVED`, включая `TAVILY_API_KEY`) из встроенного `agent/models.toml` и сравнивает нормализованные URL. Пользовательские настройки не могут менять привязку ключа к `base_url`.
4. **Единый построитель провайдера.** `agent.runtime.build_provider` обслуживает и чат, и одноразовый CLI. Чтение `~/.hermes/.env` удалено.
5. **Единый резолвер генератора изображений.** Приоритет: `settings.image_model` → `image_model` пресета чата (только при `free = true`) → `defaults.image_model` (только при `free = true`). Доступны только модели с настроенными ключами. Платная модель никогда не выбирается автоматически, а при ошибке или исчерпании квоты переключение не выполняется. Выбор разрешается до `confirm()` и записывается в аргументы вызова, чтобы превью, выполнение и `operation_key` совпадали. Без настроенных ключей или без `magick` инструмент `image_generate` не регистрируется; смена доступна командой `/image-model [имя|auto]` с пометкой `free`/`paid`.
6. **Защита от повторения.** Тест `tests/test_no_hardcoded_models.py` извлекает все имена моделей, `base_url`, хосты и переменные ключей из реестра и падает при их появлении в `agent/**/*.py`, а также при совпадении с шаблонами семейств моделей (`gemini-`, `qwen`, `llama`, `flux`, `nemotron`, `gpt-`).

## Последствия

- Переименование модели или добавление нового провайдера с поддержанным протоколом сводится к правке `agent/models.toml` без изменения Python-кода; ключ нового провайдера автоматически читается из `AGENT_ENV_DIR`.
- Пользователям, хранившим `NVIDIA_API_KEY` в `~/.hermes/.env`, необходимо перенести ключ в `$AGENT_ENV_DIR/llm/providers.env` или переменную окружения `NVIDIA_API_KEY`.
- Затрагивает и уточняет [ADR-0002](0002-nvidia.md), [ADR-0012](0012-compatible.md) и [ADR-0027](0027-graphics.md).
