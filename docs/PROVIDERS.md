# Провайдеры и пределы тестового доступа

Срез 28 декабря 2026 года. Сверяйте условия конкретного аккаунта и договора перед запуском. Экспериментальный бюджет проекта $0. Данные клиентов в публичных тестах не используются.

Все модели описаны в едином реестре [agent/models.toml](../agent/models.toml), а инструкции и инструменты агента — в [agent/agent.toml](../agent/agent.toml). Основной рабочий сценарий — запуск оболочки `smith` без флагов и выбор модели внутри чата командой `/model <имя>` (выбор сохраняется в `settings.json` профиля и автоматически подхватывается при следующем запуске). Флаг `--model <имя>` служит для одноразового переопределения в скриптах и тестах.

## NVIDIA (`nvidia`, модель по умолчанию в `agent.toml`)

- Модель в реестре: `nvidia/nemotron-3.5-lightning-30b-a3b` ([карточка модели](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard), лицензия [OpenMDW 1.1](https://openmdw.ai/license/1-1/)).
- Для облачного вызова действуют [условия пробного API NVIDIA](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf), разделы 1–3. Условия допускают обработку входов и результатов для улучшения продуктов и моделей. Не передавайте закрытую переписку, персональные данные или рабочие ключи.
- Быстрая проверка с подтверждённым бесплатным доступом: `smith --model nvidia --json 'Вычисли 27*8 через calculate'`. Сверяйте `answer`, `status` и `tool_calls`. Предыдущая фиксация адаптера — [ADR-0002](adr/0002-nvidia.md).

## Alibaba (`alibaba`) и Cloudflare (`cloudflare`)

- **`alibaba`**: `qwen-flash` через международную точку Model Studio в Сингапуре (`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`). Для автоматической остановки после бесплатной квоты включите [Free Quota Only](https://www.alibabacloud.com/help/en/model-studio/new-free-quota).
- **`cloudflare`**: `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (Workers AI). Требует токен `CLOUDFLARE_API_TOKEN` и идентификатор аккаунта `CLOUDFLARE_ACCOUNT_ID`. Дневной расход сверяйте с [условиями Workers AI](https://developers.cloudflare.com/workers-ai/platform/pricing/).

## Google Gemini (`gemini`)

Пресет использует `gemini-3.1-flash-lite` через [совместимый с OpenAI интерфейс Google](https://ai.google.dev/gemini-api/docs/openai). Запуск на один раз — `smith --model gemini 'Вычисли 27*8 через calculate'`. Для сохранения выбора в чате введи `/model gemini`. Модель в общем профиле остаётся NVIDIA.

Ключ берётся из `GOOGLE_API_KEY` окружения либо из первого по имени подходящего файла `geminiapikey-*` в каталоге ключей. В файле нужна строка `GOOGLE_API_KEY=...`. Пустые значения, симлинки и файлы с несколькими жёсткими ссылками пропускаются. Автоматического переключения аккаунта при ответе API с ошибкой нет. Проверка доступности в меню подтверждает только наличие ключа. До облачного запуска проверь квоту проекта Google.

## Локальный профиль (`local`)

Запись `[models.local]` в [agent/models.toml](../agent/models.toml) указывает на `http://127.0.0.1:11434/v1` и модель `qwen3:8b` (Ollama). Сервер модели ставится отдельно; локальный протокол проверен на HTTP-фикстурах, включая потоковый ответ, вызовы инструментов и повтор транзиентных `429`/`5xx`.

## Tavily и внешний CLI `tavily-search`

- Для веб-поиска (`web_search`, `web_extract`, `/search`) требуется установленный в `PATH` исполняемый файл `tavily-search` (либо явный абсолютный путь к обычному исполняемому файлу через `AGENT_TAVILY_BIN`) и ключ `TAVILY_API_KEY`. Без `tavily-search` чат полностью работоспособен (файлы, таблицы, задачи, память, калькулятор), а в баннере отображается `Веб: tavily-search не найден`.
- [Публичные тарифы](https://www.tavily.com/pricing) и [учёт кредитов](https://docs.tavily.com/documentation/api-credits) включают 1000 бесплатных кредитов в месяц. Поиск `basic` расходует 1 кредит, `advanced` — 2. Проверьте, что платное превышение отключено.
- [Условия Tavily](https://www.tavily.com/terms) предусматривают передачу запросов сторонним поставщикам и публичным индексам. При наличии личной памяти, прочитанных локальных файлов или задач `PermissionGate` требует явного подтверждения с показом полного поискового запроса.

## Локальные зависимости и каталог ключей

Единственная runtime-зависимость пакета — `prompt-toolkit` (3-clause BSD; транзитивно `wcwidth`, MIT).

| Модель | Файл относительно `AGENT_ENV_DIR` | Что читается |
| --- | --- | --- |
| `nvidia` | `llm/providers.env` | `NVIDIA_API_KEY` |
| `gemini` | `geminiapikey-*` | `GOOGLE_API_KEY` |
| `alibaba` | `alibaba` | `ALIBABA_API_KEY` |
| `cloudflare` | `cloudflare-workers` | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |

Ключи из переменных окружения имеют приоритет. При запуске через `smith` (или `make chat`) `AGENT_ENV_DIR` автоматически указывает на `~/.env`, если каталог существует и переменная не задана явно. Программа читает только именованные строки без запуска shell, с проверкой `O_NOFOLLOW` и привязкой зарезервированных ключей к официальным хостам. При отсутствии ключа у выбранной по умолчанию модели `smith` (без явного `--model`) автоматически выбирает первый доступный пресет и сообщает об этом в баннере.

```sh
smith                                      # чат на сохранённой модели (выбор внутри: /model, /settings)
smith --model alibaba                      # одноразовый запуск чата на Alibaba (qwen-flash)
smith --demo                               # изолированный офлайн-показ без сети и ключей
smith '/tasks'                             # однократная локальная команда в профиле агента
```
