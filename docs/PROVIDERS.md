# Провайдеры и пределы тестового доступа

Срез 28 декабря 2026 года. Сверяйте условия конкретного аккаунта и договора перед запуском. Экспериментальный бюджет проекта $0. Данные клиентов в публичных тестах не используются.

Все модели описаны в едином реестре [agent/models.toml](../agent/models.toml), а инструкции и инструменты агента — в [agent/agent.toml](../agent/agent.toml). Переключение модели выполняется флагом `--model <имя>` или командой `/model <имя>` в чате.

## NVIDIA (`--model nvidia`, по умолчанию)

- Модель в реестре: `nvidia/nemotron-3.5-lightning-30b-a3b` ([карточка модели](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard), лицензия [OpenMDW 1.1](https://openmdw.ai/license/1-1/)).
- Для облачного вызова действуют [условия пробного API NVIDIA](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf), разделы 1–3. Условия допускают обработку входов и результатов для улучшения продуктов и моделей. Не передавайте закрытую переписку, персональные данные или рабочие ключи.
- Быстрая проверка инструмента с подтверждённым бесплатным доступом: `smith --model nvidia --json 'Вычисли 27*8 через calculate'`. Сверяйте `answer`, `status` и `tool_calls`. Предыдущая фиксация адаптера — [ADR-0002](adr/0002-nvidia.md).

## Alibaba (`--model alibaba`) и Cloudflare (`--model cloudflare`)

- **`alibaba`**: `qwen-flash` через международную точку Model Studio в Сингапуре (`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`). Для автоматической остановки после бесплатной квоты включите [Free Quota Only](https://www.alibabacloud.com/help/en/model-studio/new-free-quota).
- **`cloudflare`**: `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (Workers AI). Требует токен `CLOUDFLARE_API_TOKEN` и идентификатор аккаунта `CLOUDFLARE_ACCOUNT_ID`. Дневной расход сверяйте с [условиями Workers AI](https://developers.cloudflare.com/workers-ai/platform/pricing/).

## Локальный профиль (`--model local`)

Запись `[models.local]` в [agent/models.toml](../agent/models.toml) указывает на `http://127.0.0.1:11434/v1` и модель `qwen3:8b` (Ollama). Сервер модели ставится отдельно; локальный протокол проверен на HTTP-фикстурах, включая потоковый ответ и вызовы инструментов.

## Tavily

- [Публичные тарифы](https://www.tavily.com/pricing) и [учёт кредитов](https://docs.tavily.com/documentation/api-credits) включают 1000 бесплатных кредитов в месяц. Поиск `basic` расходует 1 кредит, `advanced` — 2. Проверьте, что платное превышение отключено.
- [Условия Tavily](https://www.tavily.com/terms) предусматривают передачу запросов сторонним поставщикам и публичным индексам. При наличии личной памяти, прочитанных локальных файлов или задач агент требует явного подтверждения с показом полного поискового запроса.

## Локальные зависимости и каталог ключей

Единственная runtime-зависимость пакета — `prompt-toolkit` (3-clause BSD; транзитивно `wcwidth`, MIT).

| Модель | Файл относительно `AGENT_ENV_DIR` | Что читается |
| --- | --- | --- |
| `nvidia` | `llm/providers.env` | `NVIDIA_API_KEY` |
| `alibaba` | `alibaba` | `ALIBABA_API_KEY` |
| `cloudflare` | `cloudflare-workers` | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |

Ключи из переменных окружения имеют приоритет. При запуске через `smith` (или `make chat`) `AGENT_ENV_DIR` автоматически указывает на `~/.env`, если каталог существует и переменная не задана явно. Программа читает только именованные строки без запуска shell, с проверкой `O_NOFOLLOW` и привязкой зарезервированных ключей к официальным хостам.

```sh
smith                                      # чат на модели по умолчанию (nvidia)
smith --model alibaba                      # чат на Alibaba (qwen-flash)
smith --model cloudflare                   # чат на Cloudflare (Llama 3.3 70B)
smith --demo                               # изолированный офлайн-показ без сети и ключей
```
