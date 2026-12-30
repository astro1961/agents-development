# Smith · передача работы

**Ветка** `v2` · 31 декабря 2026 · на `866b7a6` в серии report Gemini 2/3, NVIDIA 0/1. Добавлена выдача суммы вместе со средним в `table_aggregate`, нужна повторная серия. После `f98149f` [сокращены копии повторных чтений](ROADMAP.md#повторные-чтения). В `f98149f` разделены индикаторы последнего запроса, истории и расхода за сеанс. Разбивка по компонентам в `/context`. Сверь Git и [правила](../AGENTS.md).

## Состояние

- [План первого релиза](RELEASE_PLAN.md) предлагает остановить расширение функций и перейти к приёмке. Сборка `0.1.0` для тестов. Публикации нет. [Ревью V2](REVIEW-V2.md) и метка `v2-stable` (`b34ec77`) относятся к прошлой версии.
- [Расписания](adr/0026-task-schedules.md) `9ba5859`. [Команды](../README.md#повторяющиеся-задачи-и-напоминания), [календарь](../agent/schedule.py), [хранилище](../agent/tasks.py), [тесты](../tests/test_schedule.py). При закрытом чате напоминания ждут входа. При аварии между отметкой и показом возможен пропуск.
- [Графика](adr/0027-graphics.md). Локальная отрисовка `1aa1630`, композиция и доставка `d09f8fe`, внешняя генерация `d568f3b`, [навык](../agent/builtin_skills/visual-design/SKILL.md) и объект `spec` в [схемах](../agent/graphics.py) `7048364`. [Примеры](../README.md#графика-в-чате).
- После `02269fb` исправлены пять ложных успехов [проверки графики](../tests/test_graphics_eval.py). На `3847fff` Gemini прошла все три сценария один раз. Баллы ниже относятся к старой методике.
- Облако на синтетике. Cloudflare создал PNG 1024×1024; генератор Gemini выключен, проверен на имитаторе. Повторяемый бенчмарк [graphics_eval.py](../evals/graphics_eval.py) (`--scenario graphics`) и правки подложки `rect` / `skill_load` подняли прохождение живой серии (2×4 пресета) с 15/24 до [21/24](MODEL_ISSUES.md#повторяемый-бенчмарк-graphics-и-правки-30-декабря-2026) (`gemini` 6/6, `alibaba` 6/6, `nvidia` 5/6, `gemini35` 4/6; `cloudflare` в `rate_limit`).
- `722f353` исправляет дерево рабочей папки из `f8add98`. Выбор, изменение размеров, свёрнутые ветви, неоднозначные имена и клики проверены в [Cockpit](../tests/test_ui_cockpit.py).
- Реальная NVIDIA повторяла отказанную запись через другой инструмент. Отказ в `core.py` теперь привязан и к пути на время хода. [Регрессии](../tests/test_audit_regressions.py) включая отдельный профиль и повторный запрос.
- `make check` 381 тест, Ruff и mypy. `make eval` 20/20, контекст 5/5 при 36 682 символах, FTS5 9/10. На `e9ca87d` [собраны и проверены](RELEASE_PLAN.md#кандидат-e9ca87d-30-декабря-2026) два идентичных wheel (`6337e566...`) на Python 3.11–3.14; после правок `graphics.py`/`skills.py` для выпуска `0.1.0` пересобрать wheel.
- Живые проверки Ollama остановлены по сообщению пользователя. Обе модели ранее пропускали `calculate`. Использовать имитатор до восстановления доступа. Сохранить чужие файлы вне Git.

## Следующий шаг

- [Приёмка](RELEASE_PLAN.md). Проверены память, `/private` и удаление после перезапуска. На `40dd784` Gemini прошла 3/3 проверок `report`. В вебе исправлен пропуск валидации ссылок после отказа, 40 граничных случаев пройдены, проверен живой Tavily.
- Живой визуальный осмотр в окне Herdr пройден (`692d5b4`). Закрыты баги А1–А2 (`drawing.py`, `core.py`) и установлен патч Б на внешние хуки в `~` (`test_governance.py` 6/6). Пользователь переходит к вопросам по интерфейсу; финальную приёмку `0.1.0` отложил на позже.
- В [TODO](TODO.md) остаются: приёмка/пересборка `0.1.0`, живой Ghostty и отложенная проверка Ollama. См. [реестр сбоев моделей](MODEL_ISSUES.md).

## Открывать по задаче

- Ollama — [проверка сервера](../agent/ollama.py), [выбор модели](../agent/config.py), [тесты](../tests/test_ollama.py).
- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [тест расчётов](../evals/tool_eval.py), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Память — [memory.py](../agent/memory.py), [search.py](../agent/search.py), [источники](../tests/test_memory_sources.py), [очистка](../tests/test_memory_cleanup.py).
- Восстановление — [checkpoint.py](../agent/checkpoint.py), [harness.py](../agent/harness.py), [тесты с аварийным выходом](../tests/test_checkpoint.py).
- Чат — [команды](../agent/chat.py), [экран и клавиши](../agent/ui/layout.py), [лента](../agent/ui/state.py), [диалоги](../agent/ui/modals.py), [подсказки](../agent/ui/completer.py), [палитра](../agent/ui/theme.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md), [косяки моделей](MODEL_ISSUES.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
