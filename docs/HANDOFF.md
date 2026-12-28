# Handoff — agents-development (2026-12-28)

## Текущее состояние
Репозиторий приведён к стабильной релизной архитектуре личного терминального агента `smith` с закрытыми дефектами обоих аудитов от 28.12.2026 (аудит безопасности/целостности + архитектурное ревью с живой проверкой на облачных моделях):
- **Конфиги и чат-настройки:** [agent/models.toml](../agent/models.toml) (реестр моделей `nvidia`, `alibaba`, `cloudflare`, `local`, `demo`), единый [agent/agent.toml](../agent/agent.toml) и сохраняемые настройки внутри чата `profiles/agent/settings.json` (`0600` — запоминает `/model <имя>` и `/think on|off`, команда `/settings`, автовыбор доступной модели при отсутствии ключа).
- **Ядро и политики (`PolicyGate`, `core.py`, `llm.py`, `providers.py`):**
  - Единая политика `PolicyGate` на основе метаданных риска `ToolSpec` (`mutating`, `reads_private`, `sends_external`, `untrusted_output`, `domain`) с fail-closed поведением на неизвестные инструменты.
  - Учёт действий в `TaskContext.actions`, отслеживание `InvalidArguments` мутирующих операций, мягкий переход к финальному синтезу при `tool_limit`/`output_limit`/`context_limit`, запись выполненных до сбоя мутаций в историю сессии, head+tail-обрезка старых наблюдений в `Request.fit_context()`, ленивая загрузка `references/*.md` в `skill_load(name, file=...)` с диагностикой пропусков в `/skills`, `memory_propose` (`add`/`edit`/`forget` по `entry_id` с цитатой и `/accept`-диффом), ограниченный повтор HTTP `429`/`5xx` в `OpenAICompatibleProvider`.
  - `DateHook` передаёт только дату (`YYYY-MM-DD`, сохраняя KV-кэш); `LanguageHook` понимает `по-французски`/`по-немецки` и не переписывает чистые CLI-команды; `has_secret()` не даёт ложных срабатываний на `task-scheduler`/`risk-assessment` и дополнительно ловит токены GitHub, AWS и пароли в URL.
- **Инструменты и чат (`files.py`, `tables.py`, `web.py`, `tasks.py`, `chat.py`, `cli.py`, `evals/live_eval.py`):**
  - `file_list`/`file_search` используют обход в ширину (BFS), поддерживают `~/` из домашней папки, подстрочный поиск и глубину до 6 при `glob != "*"`, подсказки похожих путей/токенов при опечатках и `ActionError` (`✗`) на промахах; `file_read` читает текст/Markdown до 2 МБ и `.docx`/read-only `.pdf` (через `pdftotext` по stdin) до 5 МБ с честным диапазоном строк и оглавлением до 35 заголовков; `file_patch` поддерживает удаление фрагмента (`new_text=""`); `FilesHook` выдаёт `Cached`-подсказку при повторном чтении. Встроены навыки `check-sources`, `director-brief`, `code-review` (`references/checklist.md`) и `table-audit` (`references/checks.md`).
  - Чат поддерживает выход по двойному `Ctrl+C`, интерактивный выбор модели в `/model` (по номеру, имени, подстроке или `--имя`), умное сжатие `/compact` через активную модель с локальным fallback, цветовой индикатор заполнения `ctx` в нижней панели, подсказку ближайшей команды (`/mdoel` → `/model`) и перехват русской раскладки (`.учше` → `/exit`). При любом прерванном/ошибочном ходе ядро автоматически передаёт `<previous_attempt>` в следующий запрос без `/continue`, а после успешного хода с локальными инструментами переносит до 4 свежих наблюдений в `<prior_evidence>` (с фильтрацией секретов, `PolicyGate` и очисткой при `/new`/`/private`/`/resume`/`/forget`). `select_history()` всегда сохраняет последний ход приоритетно, а окно истории расширено до `history_turns=20`, `history_chars=48000` (лимиты: `max_tokens=8192` в `models.toml`, `max_steps=18`, `max_tool_calls=15`, `max_result_chars=8000`, `context_chars=120000` в `agent.toml`).
  - `evals/live_eval.py` (`make live-eval`) прогоняет 7 синтетических публичных сценариев в изолированных временных каталогах на живых облачных моделях.
  - `tables.py` контекстно различает тысячи (`$1,234` / `1,234` рядом с `99.50`) и десятичную запятую (`0,10`), отказывая при чисто неоднозначных или смешанных колонках вместо ошибки в 1000×.
  - `web.py` и `WebPolicy`: сохранение `previous_sources` прошлого хода для «Открой [1]» (сброс на `/new`/`/private`/`/resume`), передача отказов прочих инструментов в синтез и мягкая деградация при отсутствии вымышленных ссылок (строгий `invalid_citations` на выдуманные URL/`[N]`).
  - `tasks.py`: лимит файла увеличен до 48 КБ (вмещает 200 кириллических задач).
  - Глобальная команда `smith` ([bin/smith](../bin/smith) ← `~/.local/bin/smith`): без аргументов в TTY открывает чат на сохранённой модели; в one-shot (`smith '/tasks'`, `smith 'вопрос'`) использует `agent.toml` + `settings.json`, читает многострочный pipe, поддерживает TTY-подтверждения и не засоряет `stderr` при уровне логов по умолчанию; офлайн-показ доступен по `smith --demo`.

## Быстрый запуск
```bash
smith                                      # интерактивный чат из любой папки (/model, /think, /settings)
smith '/tasks'                             # однократная локальная команда в профиле агента
smith --demo                               # изолированный офлайн-показ без сети и ключей
make check && make eval && make retrieval-benchmark
make live-eval MODEL=alibaba               # ручной прогон 7 сценариев на облачной модели
```
