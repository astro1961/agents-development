# Smith · передача работы

**Ветка** `v2` · 30 декабря 2026 · кандидат `e9ca87d` (исправления `66b64e4`..`b66e227` + релизные заметки). Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- [План первого релиза](RELEASE_PLAN.md) предлагает остановить расширение функций и перейти к приёмке. Сборка `0.1.0` для тестов. Публикации нет. [Ревью V2](REVIEW-V2.md) и метка `v2-stable` (`b34ec77`) относятся к прошлой версии.
- [Расписания](adr/0026-task-schedules.md) `9ba5859`. [Команды](../README.md#повторяющиеся-задачи-и-напоминания), [календарь](../agent/schedule.py), [хранилище](../agent/tasks.py), [тесты](../tests/test_schedule.py). При закрытом чате напоминания ждут входа. При аварии между отметкой и показом возможен пропуск.
- [Графика](adr/0027-graphics.md). Локальная отрисовка `1aa1630`, композиция и доставка `d09f8fe`, внешняя генерация `d568f3b`, [навык](../agent/builtin_skills/visual-design/SKILL.md) и объект `spec` в [схемах](../agent/graphics.py) `7048364`. [Примеры](../README.md#графика-в-чате).
- Облако на синтетике. Cloudflare создал PNG 1024×1024. Генератор Gemini выключен, проверен на имитаторе. [Пресеты чата](MODEL_ISSUES.md#графика-на-7048364) прошли 11/15 структурных проверок. Есть ошибки чисел, вызовов и читаемости.
- `722f353` исправляет дерево рабочей папки из `f8add98`. Выбор, изменение размеров, свёрнутые ветви, неоднозначные имена и клики проверены в [Cockpit](../tests/test_ui_cockpit.py).
- Реальная NVIDIA повторяла отказанную запись через другой инструмент. Отказ в `core.py` теперь привязан и к пути на время хода. [Регрессии](../tests/test_audit_regressions.py) включая отдельный профиль и повторный запрос.
- `make check` 371 тест, Ruff и mypy. `make eval` 20/20, контекст 5/5 при 36 682 символах, FTS5 9/10. На `e9ca87d` [собраны и проверены](RELEASE_PLAN.md#кандидат-e9ca87d-30-декабря-2026) два идентичных wheel (`6337e566...`), по 371 тесту и три замера на Python 3.11–3.14; откат профиля проверен на `40dd784`.
- Живые проверки Ollama остановлены по сообщению пользователя. Обе модели ранее пропускали `calculate`. Использовать имитатор до восстановления доступа. Сохранить чужие файлы вне Git.

## Следующий шаг

- [Приёмка](RELEASE_PLAN.md). Проверены память, `/private` и удаление после перезапуска. На `40dd784` Gemini прошла 3/3 проверок `report`. В вебе исправлен пропуск валидации ссылок после отказа, 40 граничных случаев пройдены, проверен живой Tavily.
- Кандидат `e9ca87d` собран и проверен на Python 3.11–3.14; баги Cockpit (`bd0c06e`) и вывода изображений (`b66e227`) закрыты. Живой визуальный осмотр в окне Herdr пройден (`/view`, inline PNG, 35-строчный ответ, `PgUp/PgDn`, `Ctrl+B`, подтверждение `file_write` `0600`, узкий сплит с откатом к карточке и пересчётом `/view`). Остались решение пользователя о теге `0.1.0` и осмотр на машине с Ghostty (на этой машине не установлен).
- В [TODO](TODO.md) сохранены осмотр на живом Ghostty, повторяемость графики и отложенный аудит внешних хуков. См. [реестр сбоев моделей](MODEL_ISSUES.md).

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
