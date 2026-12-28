# Хуки агента

В чате команда `/hooks` перечисляет активные обработчики текущего профиля в порядке вызова. Все хуки работают синхронно в процессе Python. Журнал разработки проекта `docs/agent-log.jsonl` действует независимо.

## Подтверждение вызовов в терминале

В стандартной конфигурации [agent/agent.toml](../agent/agent.toml) подтверждение через `ApprovalHook` включено для всех изменяющих инструментов файлов, таблиц и удаления задач:

```toml
confirm_tools = ["file_write", "file_patch", "table_write", "task_delete"]
```

Дополнительно `PolicyGate` запрашивает подтверждение динамически (по метаданным `ToolSpec`):
- перед отправкой запроса во внешние инструменты (`sends_external=True`, например `web_search`/`web_extract`), если в текущей задаче или сессии уже участвовали приватные данные (`reads_private=True`, непустая память или восстановленная история `/resume`);
- перед любой мутирующей операцией (`mutating=True`), если в текущей задаче уже выполнялись внешние веб-вызовы;
- перед изменением задач (`domain="tasks"`), если в текущей задаче уже читались недоверенные внешние данные (`untrusted_output=True` из веба, файлов, таблиц или заметок);
- по умолчанию fail-closed (`AskUser`) для инструмента без объявленных метаданных.

В интерактивном терминале (чат и однократный запуск `smith` в TTY) агент показывает превью/diff (с возможностью раскрыть полный текст командой `полный` / `п`) и запрашивает `[да/Нет]`. Только `да`, `д`, `yes`, `y` разрешают один вызов. Явный отказ возвращает модели мягкий отказ `Deny(..., terminal=False)`, чтобы она продолжила без этого действия. Если интерактивного терминала нет (или указан `--json`), неподтверждённый вызов завершается с `forbidden_tool`. **Ожидание подтверждения пользователя приостанавливает отсчёт wall-clock дедлайна задачи.** Указание неизвестного или недоступного инструмента в `confirm_tools` приводит к ошибке загрузки профиля.

## Встроенные хуки сессии

| Хук | Назначение |
|---|---|
| `DateHook` | Добавляет текущую дату в ISO-формате (`YYYY-MM-DD`, без минут, чтобы не сбрасывать KV-кэш префикса) |
| `LanguageHook` | Пассивная страховка языка: 0 лишних символов на обычных ходах; при срыве прозы в чужой алфавит делает 1 мягкий повтор `final_only=True` (учитывает запросы перевода и CLI-команды) |
| `PolicyGate` (`Isolation`) | Единая политика изоляции по метаданным `ToolSpec` (`reads_private`, `sends_external`, `untrusted_output`, `mutating`, `domain`); сессионный taint сохраняется при `/resume` и сбрасывается на `/new`/`/private` |
| `WebPolicy` | Лимиты 2 `web_search` + 2 `web_extract`, защита от повтора веб-вызовов, синтез с передачей отказов прочих инструментов, проверка ссылок `[1]` (1 повтор при ошибке; мягкая деградация с припиской при отсутствии выдуманных URL/номеров, строгий `invalid_citations` на вымышленные ссылки) |
| `MemoryHook` | Подстановка `SOUL.md` и `<user_memory_data>`, отметка `private_context` при непустой памяти |
| `SkillHook` | Подключение выбранного/закреплённого `SKILL.md` и запрет повторного `skill_load` в одной задаче |
| `FilesHook` | Напоминание о `<file_data>` и подсказка `Cached(...)` на повторное чтение того же файла/диапазона (третий повтор останавливается `no_progress`) |
| `TasksHook` | Напоминание о `<tasks_data>` как о недоверенных личных данных |
| `ApprovalHook` | Запрос подтверждения для инструментов из `confirm_tools` |
| `Telemetry` | Структурированные события `task_started` и `task_finished` в локальный JSONL-журнал (только метаданные и токены) |

## Подключение пользовательского хука из Python

```python
from agent.config import demo_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.hooks import Allow, Deny, Hook, TaskContext, Verdict
from agent.runtime import open_session
from agent.tools import ToolCall


class BlockCalculator(Hook):
    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        return Deny() if call.name == "calculate" else Allow()


with open_session(demo_profile(), hooks=[BlockCalculator()]) as session:
    result = run_task("7*6", session, DemoProvider())
    assert result.status == "forbidden_tool"
    assert result.tool_calls == 0
```

Используйте только доверенный код: хук видит вопрос, историю, наблюдения и `TaskContext`. Создавайте отдельный экземпляр для каждой сессии и пишите в журнал только безопасные метаданные.

## События жизненного цикла

Каждой задаче соответствует отдельный `TaskContext`: `question`, `step`, `tool_calls`, `observations`, `actions` (список `ActionRecord` с фактическим статусом `ok`/`failed`/`declined` и флагом `mutating`), `remaining_s`, `duration_ms`, `tool_ms`, `cached`, `final_only`.

| Метод `Hook` | Когда вызывается | Возвращаемое значение |
|---|---|---|
| `on_session_reset()` | При `/new`, `/private`, `/resume` | `None` |
| `on_history_restored()` | После `/resume` с непустой историей | `None` |
| `on_task_start(ctx)` | Один раз в начале `run_task` | Начальный `ToolCall` (например `/search`) или `None` |
| `before_model(ctx, request)` | Перед каждым обращением к модели | `Request` (через `dataclasses.replace`) |
| `after_model(ctx, reply, *, last)` | После ответа провайдера | `Answer`, `ToolCall`, `ToolBatch` или `None` для повтора в пределах бюджета |
| `before_tool(ctx, call)` | После проверки прав профиля, до вызова инструмента | `Allow()`, `Deny(...)`, `AskUser()`, `Cached(text)` или `FinishTools()` |
| `after_tool(ctx, observation)` | После выполнения инструмента (включая `ActionError`) или кэша | Строка результата для следующего обработчика |
| `on_task_end(ctx, result)` | При завершении задачи с любым статусом | `None` |

### Важные правила цепочки

- Локальные команды чата (`/hooks`, `/memory`, `/files`, `/tasks`, `/settings` и др.) не запускают `run_task`.
- Если любой хук переопределяет `after_model` (в облачном чате это всегда `LanguageHook` и `WebPolicy`), чат буферизует ответ до окончания проверок (показывая живой таймер ожидания) и затем рендерит готовый Markdown.
- `Deny()` (по умолчанию `terminal=True`) немедленно останавливает задачу с `forbidden_tool`. `Deny(reason, terminal=False)` возвращает модели наблюдение с `error=True`, скрывает инструмент в этой задаче и позволяет завершить ответ без него.
- `Cached(text)` подменяет результат без расхода квоты `tool_calls`, но не отменяет `Deny` или `AskUser`.
- `FinishTools()` останавливает пакет вызовов и переводит задачу в режим `final_only=True` для финального синтеза.
- Необработанное исключение хука останавливает задачу со статусом `hook_error` и логирует `exc_type` без приватного содержимого. При сбое в `on_task_end` логируется `hook_cleanup_failed`, остальные обработчики завершения всё равно выполняются.
