# OpenRouter для финального benchmark

OpenRouter предоставляет OpenAI-совместимый API и маршрутизирует один и тот же GPT-OSS model ID между хостинг-провайдерами. Запросы для RAG и судейства идут через него; Groq исключён из списка провайдеров, порядок подбирается по пропускной способности. Это снижает зависимость от лимитов одного upstream, но не гарантирует отсутствие временных 429. OpenRouter автоматически пробует другие доступные upstream-провайдеры.

## Подготовка

1. Создайте ключ OpenRouter и пополните баланс. Минимальный платёж сейчас $5; стандартная комиссия 5,5% взимается при покупке кредитов (итого списание будет немного больше $5). Ключ добавьте только в локальный `.env`; не вставляйте его в чат и не коммитьте.
2. Если в панели доступен лимит расходов для ключа, задайте его до запуска.
3. Добавьте в локальный `.env`:

```dotenv
OPENROUTER_API_KEY=ваш_ключ
OPENROUTER_MODEL=openai/gpt-oss-20b
OPENROUTER_JUDGE_MODEL=openai/gpt-oss-120b
```

4. Проверьте соединение и список моделей:

```bash
python -m warhammer smoke-api openrouter20
python -m warhammer smoke-api openrouter120
```

## Финальный запуск

```bash
python -m warhammer benchmark --dataset benchmarks/reviewed-v2 --split test --final --calibration .2
```

Изменились модели и API-маршруты, поэтому для сопоставимости создаётся новый run ID. Не добавляйте `--resume-run` с ID прогона на Groq и Cloud.ru: приложение правильно отклонит несовпадающий манифест. Старые ответы остаются в старом каталоге результатов.

В benchmark пять RAG-систем и основной судья используют OpenRouter. Бейзлайны GPT-OSS через Groq и GigaChat через Cloud.ru сохраняются как отдельные системы для сравнения. Второй судья использует GPT-OSS 20B через OpenRouter.

Опция `provider.sort=throughput` выбирает среди доступных upstream-провайдеров по пропускной способности, а `provider.ignore=["groq"]` исключает Groq. Параметр включён в код запросов; OpenRouter может всё равно вернуть ошибку, если оставшиеся провайдеры перегружены или недоступны. Цены зависят от выбранного upstream и тарифа модели; проверьте расходы в Dashboard во время прогона.

Параметры маршрутизации и цены описаны в [OpenRouter Provider Selection](https://openrouter.ai/docs/guides/routing/provider-selection) и [карточке GPT-OSS 20B](https://openrouter.ai/openai/gpt-oss-20b/pricing).
