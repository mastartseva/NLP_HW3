# Hugging Face Inference Providers для benchmark

Вместо прямого OpenRouter этот запуск использует Hugging Face Inference Providers: API-ключ и биллинг идут через Hugging Face, а GPT-OSS запрашивается через OpenAI-совместимый endpoint. Hugging Face выбирает быстрого доступного поставщика и может переключиться на другого, если провайдер ограничил запрос. Его router внутренне использует инфраструктуру OpenRouter; входить на сайт OpenRouter для этого не нужно.

## Подготовка

1. Войди или зарегистрируйся на [Hugging Face](https://huggingface.co).
2. Открой Settings → Access Tokens и создай fine-grained token с разрешением **Make calls to Inference Providers**. Сохрани токен: его нельзя отправлять в чат или коммитить.
3. Inference Providers оплачиваются по тарифу выбранного upstream-поставщика. В аккаунте можно использовать включённые кредиты, если они доступны, либо добавить кредиты; проверь биллинг в Hugging Face перед запуском. Актуальные условия приведены в [Pricing and Billing](https://huggingface.co/docs/inference-providers/main/pricing).
4. Добавь в локальный `.env`:

```dotenv
HF_TOKEN=твой_hf_токен
HF_GPTOSS_MODEL=openai/gpt-oss-20b
HF_GPTOSS_JUDGE_MODEL=openai/gpt-oss-120b
```

## Проверка и запуск

```bash
python -m warhammer smoke-api hf20
python -m warhammer smoke-api hf120
python -m warhammer benchmark --dataset benchmarks/reviewed-v2 --split test --final --calibration .2
```

Изменились модели и API-маршруты, поэтому запуск создаст новый run ID. Не указывай `--resume-run` со старым ID прогона на Groq и Cloud.ru. Старые результаты останутся на месте.

Пять RAG-систем и оба судьи используют Hugging Face Inference Providers с GPT-OSS 20B/120B. Бейзлайны GPT-OSS на Groq и GigaChat на Cloud.ru остаются прежними и могут по-прежнему упереться в их собственные лимиты.

Официальные инструкции:
- [gpt-oss на Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/guides/gpt-oss)
- [OpenAI-совместимый endpoint и маршрутизация](https://huggingface.co/docs/inference-providers/en/index)
