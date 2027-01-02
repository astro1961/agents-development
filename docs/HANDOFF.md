# Smith · передача работы

**Ветка** `v2` · 2 января 2027 · выполнен план `smith-v2-fix` (F0–F4) поверх `a154d28`. Сверь `git status -sb` и `git log -3 --oneline`. [Правила](../AGENTS.md).

## Состояние

- **F0 (зелёная база и CI):** исправлена тень `payload` в `tests/test_files.py`, добавлены `skipUnless` для `rsvg-convert`/`magick` в `tests/test_graphics_eval.py`, закреплены `ruff==0.16.8` и `mypy==1.20.2` в `pyproject.toml`/`uv.lock`, добавлен `.github/workflows/check.yml`.
- **F1 (единый реестр):** в `agent/models.toml` введены `[defaults]`, `[providers.*]`, `[models.*]`, `[image_models.*]` ([ADR-0028](adr/0028-provider-model-registry.md)). Удалены `DEFAULT_MODEL`, `MODEL`, `NVIDIAProvider`, тип `provider="nvidia"`, жёсткие URL/хосты/имена моделей и чтение `~/.hermes/.env`. Единый `build_provider()` в `agent/runtime.py`; `credentials.py` строит привязки и `_RESERVED` из реестра с нормализацией URL.
- **F2 (генерация изображений):** адаптеры выбираются по протоколу (`cloudflare_run`, `gemini_interactions`), единый резолвер (`settings.image_model` → бесплатная `image_model` пресета → `defaults.image_model`) пишется в аргументы до `confirm()`. Удалён `AGENT_GEMINI_IMAGES`, добавлен `/image-model [имя|auto]` (`free`/`paid`), валидация `aspect_ratio`, многострочные промпты, выбор последнего изображения, отключение `image_generate` без ключей или `magick`.
- **F3 (ядро):** повтор `file_write` решается по факту отсутствия успешного `file_write` и отказа пользователя (без эвристики по слову «не»); проверка `max_tool_calls` перенесена до `confirm()`.
- **F4 (защита и документация):** добавлен `tests/test_no_hardcoded_models.py`, оформлен [ADR-0028](adr/0028-provider-model-registry.md), обновлены `AGENTS.md`, `PROVIDERS.md`, `RELEASE_PLAN.md`, `DESIGN.md`, `ARCHITECTURE.md`. Закрыты замечания ревью (1 BLOCKER + 3 MAJOR) и все пункты R1–R5 (`FILE_TOOLS` в отчётах, независимость тестов от `magick`, схема `image_generate`, `params` в `models.toml`, объяснение недоступности генерации).
- Файлы пользователя вне Git в корне не трогать. Живые облачные запросы не запускались.

## Проверки

- `make check` (406 тестов, 0 skip, `ruff check`, `ruff format --check`, `mypy`), прогон без `magick` (0 падений) и `make eval` (20/20) — зелёные. GitHub Actions `Check` на `v2` зелёный.
- Живые модели, пересборка wheel `0.1.0` и визуальная проверка в Herdr/Ghostty на новой сборке не выполнялись.

## Следующий шаг

- По согласию владельца: выбрать/уточнить бесплатные модели в `agent/models.toml`, при необходимости прогнать живые сценарии и пересобрать wheel `0.1.0` по [плану релиза](RELEASE_PLAN.md).
- Задачи после выпуска остаются в [TODO](TODO.md).

## Открывать по задаче

- Реестр и ключи — [models.toml](../agent/models.toml), [config.py](../agent/config.py), [credentials.py](../agent/credentials.py), [test_registry.py](../tests/test_registry.py), [test_no_hardcoded_models.py](../tests/test_no_hardcoded_models.py).
- Транспорт и runtime — [llm.py](../agent/llm.py), [runtime.py](../agent/runtime.py), [chat.py](../agent/chat.py).
- Изображения и графика — [image_generation.py](../agent/image_generation.py), [graphics.py](../agent/graphics.py), [capabilities.py](../agent/capabilities.py), [modals.py](../agent/ui/modals.py), [test_image_generation.py](../tests/test_image_generation.py).
- Ядро и политики — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [checkpoint.py](../agent/checkpoint.py), [test_audit_regressions.py](../tests/test_audit_regressions.py).
- Архитектура и решения — [DESIGN.md](../DESIGN.md), [ARCHITECTURE.md](../ARCHITECTURE.md), [PROVIDERS.md](PROVIDERS.md), [ADR-0028](adr/0028-provider-model-registry.md).
