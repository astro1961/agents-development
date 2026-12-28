# Handoff — agents-development (2026-12-28, ветка `v2`)

## Текущее состояние
На ветке `v2` (ответвлена от стабильного v1-чекпоинта `master@be0b974`) проведена принципиальная архитектурная перестройка ядра агента `smith` ([ADR-0016](adr/0016-transcript-react-core.md)):

- **Единый `Transcript` (`messages[]`):** [agent/conversation.py](../agent/conversation.py) и [agent/providers.py](../agent/providers.py) переведены на append-only список сообщений (`user` / `assistant(tool_calls)` / `tool` / `assistant`) с атомарным группированием ходов `group_turns()`. Удалены все перекрывающиеся прослойки v1 (`Session.interrupted`, `<previous_attempt>`, `Session.prior_evidence`, `<prior_evidence>`, `remember_ephemeral`, `Web.previous_sources`, `/continue`, `agent/recovery.py`). Модель естественно видит свои вызовы инструментов и их результаты/ошибки в последующих ходах.
- **Простой ReAct-цикл (`agent/core.py`) и единый `agent/guard.py`:** удалены [agent/hooks.py](../agent/hooks.py) и [agent/policies.py](../agent/policies.py) (10 хуков) и заменены одним модулем [agent/guard.py](../agent/guard.py) (`PermissionGate` + `build_system_prompt()` + `TaskEvents`). Все восстанавливаемые ошибки инструментов (`InvalidArguments`, `RejectedArguments`, `ActionError`, неизвестный инструмент, отказ подтверждения, дубль, `ToolFailure`) возвращаются модели как `role: "tool"` (`error=True`) для самокоррекции; `finish()` гарантированно закрывает висящие `tool_calls` при `Ctrl+C`/таймауте. Сохранены превалидация мутирующих `ToolBatch`, блок «Невыполненные изменения», автопереход в `final_only=True` и автоматический блок `Источники`.
- **Защита без ложных блокировок и облегчённый промпт:** в [agent/files.py](../agent/files.py) и [agent/tables.py](../agent/tables.py) снят regex `has_secret()` с чтения обычных файлов при сохранении всех файловых барьеров (`.env`, `.key`, `.pem`, `credentials.json`, `id_rsa`, `..`, симлинки, `O_NOFOLLOW`, `st_nlink == 1`) и строгого `has_secret()` на записи/вебе/памяти/задачах/архиве/логах. Базовые инструкции [agent/agent.toml](../agent/agent.toml) сокращены вдвое (~4.7 КБ → ~2.3 КБ).
- **Все рабочие модули v1 сохранены без потерь:** песочница файлов (BFS, `~/`, подсказки опечаток, `.docx`, `.pdf`), таблицы `Decimal` (двойной фильтр, контекстные запятые, формулы, сверка схемы), задачи `tasks.md` (48 КБ, монотонный `next_id`), память `memory_propose` (`add`/`edit`/`forget` + `/accept`), ленивые навыки (`check-sources`, `director-brief`, `code-review`, `table-audit`), чат-настройки `settings.json`, двойной `Ctrl+C`, интерактивный `/model`, живой прогресс стриминга и Markdown-рендер.

## Быстрый запуск и проверки
```bash
smith                                      # интерактивный чат из любой папки (/model, /think, /settings)
smith '/tasks'                             # однократная локальная команда в профиле агента
smith --demo                               # изолированный офлайн-показ без сети и ключей
make check && make eval && make retrieval-benchmark
make live-eval MODEL=alibaba               # ручной прогон 7 сценариев на облачной модели
```
