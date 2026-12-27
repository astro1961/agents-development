# Handoff — agents-development (2026-12-27)

## Цель следующей сессии
1. **Тестирование агента на реальных данных и реальных инструментах** (живой веб `tavily-search`, память/заметки/цитаты `/cite`, навыки `SKILL.md`, архив `/sessions`/`/resume`/`/recall`, восстановление `--recover`, делегирование `/delegate`, HTTP-сервис `AgentService`, ансамбли `Study`) на бесплатных облачных профилях (`nvidia`, `alibaba`, `cloudflare`).
2. **Выправить форматирование текста в терминальном чате** (открытая задача в `docs/TODO.md`: Markdown-рендер поверх `safe()`, отступы, переносы длинных строк, оформление блока `Источники`).

## Текущее состояние репозитория
- **Путь / ветка / HEAD:** `/home/astro/astro1961-repo/projects/agents-development`, `master`, чистая история после коммита `e33dfc8`.
- **Ключевые последние коммиты (без дублирования деталей — см. `git show <hash>`):**
  - `55138ab` — безопасность границ, ReDoS-безопасный `SECRET`, `public_url()`, `credentials.py`, pre-auth `api.py`, `Study` изоляция.
  - `0cbfe25` — учёт бюджета, гонки SDK, реальный wall-clock дедлайн и SSE в `nvidia.py`, логика ядра.
  - `d15d39a` — FTS5, архивы, `Recovery`, подпроцессы, CLI/чат, стратегии `Study`/`Router`/`improve`.
  - `f5d8602` — оптимизации (#13–#15): in-memory LRU FTS5 кэш, инкрементальный архив, SQLite WAL + O(1) `daily_usage`, HTTP/1.1 keep-alive, `final_thinking = false`.
  - `ae34058` — изоляция синтеза `Study` без инструментов + актуализация доков.
  - `2abe097` — фикс chunked SSE keep-alive (`_drain_stream_tail` + `response.isclosed()`), пробелы `Zs` в `safe()`, кириллица `й`/`ё` и русские падежи в `search.py`.
  - `d63ad0c` — замкнутая рамка `<memory_notes>` и очистка тегов против prompt injection.
  - `e33dfc8` — рабочий терминальный чат (`research.toml` по умолчанию, `make chat`, `--model`/`/model nvidia|alibaba|cloudflare`, отделённое поле ввода с `Alt+Enter`, модель в строке usage, живой вывод размышлений приглушённым курсивом `emit_reasoning`, `provider.close()`, логирование `model_switched`).
- **Проверки:** `make check` (`213/213` unittest, `ruff`, `mypy --strict`), `make eval` (`20/20`), `make retrieval-benchmark` (`3/10`, `9/10`, `8/10`), `make benchmark` (`40/40`), живой PTY-прогон чата (`7/7`).
- **Живой E2E-прогон по всем реальным инструментам (27.12.2026, публичные данные `sqlite.org`, `docs.python.org`, `nps.gov`):**
  - **PASS** — `/search site:sqlite.org`, `/sources`, `/cite 1 ...` → `MEMORY.md`, `/new` + ответ из памяти без веба (`calls=0`), подтверждение `Isolation` перед вебом при наличии `MEMORY.md`, `/sessions` + `/recall` (`alibaba` + `research.toml`).
  - **PASS** — `skill_load("check-sources")` + `web_search` + структурированный фактчекинг с подтверждёнными ссылками `[4]` `[5]` и `Источники` (`nvidia`).
  - **PASS** — живой `web_search` (`site:docs.python.org`) + `[1]` + `Источники` (`cloudflare` Llama 3.3).
  - **PASS (NVIDIA) / особенность (Alibaba)** — `memory_propose` с дословной цитатой + `/accept` + `/edit` + `/forget`: `nvidia` вызывает `memory_propose` проактивно; `qwen-flash` чаще отвечает текстом без вызова `memory_propose` (явные `/remember` и `запомни` работают локально и детерминированно на всех моделях).
  - **PASS** — `/delegate analyst` в `harnesses/assistant` на облачной `alibaba` (`144 * 25 = 3600`, `calls=2`).
  - **PASS** — `AgentService` HTTP/WSGI v1 с реальной `alibaba` (`401` без валидного Bearer, `200` `POST /v1/tasks` с `{"profile","question","request_id"}` → `323`, `GET /v1/usage` учёл `598` токенов).
  - **PASS** — `Recovery` (`--recover`): прерывание шага 2 после `calculate(345383 * 313959)` сохранило снимок в `/pending`, `/continue` доиграл ответ `108436101297` за 1 шаг и `0` повторных вызовов инструментов, очистив `pending/`.

## Опорные документы (не дублированы здесь)
- Архитектура и карта модулей: `ARCHITECTURE.md`
- Проектные решения, транспорт, безопасность, логирование: `DESIGN.md`
- Очередь задач и открытые пункты: `docs/TODO.md`
- Подключение провайдеров и ключей: `docs/PROVIDERS.md`
- Сервис v1 / HTTP API: `docs/SERVICE.md`

## Быстрый запуск рабочего чата и проверок
```bash
# Рабочий чат (NVIDIA + интернет tavily-search + память + навыки + архив)
make chat
# Сразу с Alibaba или Cloudflare (внутри чата: /model nvidia|alibaba|cloudflare)
make chat MODEL=alibaba
make chat MODEL=cloudflare

# Офлайн-проверки
make check && make eval
```
- Логи приложения: `.logs/agent.jsonl` (`0600`, ротация 1 МиБ × 3, `AGENT_LOG_LEVEL=debug|info|warn|error`, без секретов и переписки).
- Ключи берутся из `AGENT_ENV_DIR="$HOME/.env"` (уже настроены `nvidia`, `alibaba`, `cloudflare`; `tavily-search` в `PATH`).

## Обязательные ограничения
- **Бюджет `$0`:** использовать только бесплатные профили (`nvidia.toml`, `alibaba.toml`, `cloudflare.toml`) и `tavily-search`, ограничивать токены/шаги в прогонах.
- **Приватность и секреты:** не читать и не выводить файлы ключей/секреты; не отправлять в облачные API приватные данные пользователя, локальный исходный код или логи без явного разрешения. Для автопрогонов использовать изолированный `AGENT_HOME` (`tempfile.TemporaryDirectory()`).
- **Процесс (`AGENTS.md`):** перед многофайловыми правками — короткий план; один логический коммит на правку; обновлять `ARCHITECTURE.md`/`DESIGN.md`/`docs/TODO.md` в том же коммите; проверять `make check`.

## Рекомендуемые скиллы для следующей сессии
- `blackbox-testing-methodology` / `blackbox-api-ui-cli-testing` — для структурированного тестирования реальных сценариев (CLI, PTY-чат, HTTP API v1).
- `exploratory-testing-sbtm` — для исследовательского тестирования живых диалогов, переключения моделей, веба и восстановления.
- `systematic-debugging` — при разборе сбоев на реальных данных/инструментах.
- `verification-before-completion` — перед фиксацией результатов и коммитами.
