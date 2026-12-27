# Handoff — agents-development (2026-12-28)

## Текущее состояние
Репозиторий приведён к компактной релизной архитектуре личного агента:
- **Конфиги:** [agent/models.toml](agent/models.toml) (реестр моделей `nvidia`, `alibaba`, `cloudflare`, `local`, `demo`) и единый [agent/agent.toml](agent/agent.toml) (один источник правды и единая папка состояния `profiles/agent/`).
- **Возможности чата:**
  - Автоматический ответ на языке вопроса (`LanguageHook` + 1 мягкий повтор при срыве на чужой алфавит).
  - Веб-поиск (`tavily-search`) без лишних `[да/Нет]` в обычном диалоге; подтверждения с читаемым мини-diff/превью для записи файлов/таблиц, переходе локальные файлы/задачи → веб в одном ходу и непрямой правке задач.
  - Компактный старт, `/think on|off` (скрыты по умолчанию, живой таймер `… думает 1.2s`), приватная постоянная история ввода (`history.jsonl` `0600` с фильтром секретов), рендер Markdown в TTY и `PromptSession` для подтверждений.
  - Файлы и документы в песочнице (`file_*`, `/files`: текст, Markdown, read-only `.docx` на stdlib), таблицы (`.csv` `utf-8`/`cp1251`, `.tsv`, `.md`, read-only `.xlsx` на stdlib, `Decimal`-агрегация), безопасный калькулятор `Decimal` (дроби, скобки, степени, проценты `1000 - 15%`), задачи (`task_*`, `/tasks`, `/task`), память, навыки, архив диалогов и `--recover`.
  - Консольная точка входа `agent` в [pyproject.toml](pyproject.toml) (`uv tool install -e .` → запуск `agent chat` из любой папки).

## Быстрый запуск
```bash
make chat                                  # универсальный чат (NVIDIA по умолчанию)
make chat MODEL=alibaba WORKSPACE=/path    # выбор модели и рабочей папки
make demo                                  # офлайн-показ без сети и ключей
make check && make eval && make retrieval-benchmark
```
