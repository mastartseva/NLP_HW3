# Hugging Face Inference Providers для benchmark

Вместо прямого OpenRouter этот запуск использует Hugging Face Inference Providers: API-ключ и биллинг идут через Hugging Face, а GPT-OSS запрашивается через OpenAI-совместимый endpoint. Конкретный upstream-провайдер определяется маршрутизацией Hugging Face и настройками аккаунта. Для использования этого endpoint отдельный аккаунт OpenRouter не нужен.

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


## Ошибка Groq `Failed to generate JSON` в Streamlit

HF Router может вернуть HTTP 400 с вложенной ошибкой Groq и `metadata.provider_name=Groq`. В этом случае подтверждён сбой генерации JSON у upstream-провайдера; само по себе это не означает отсутствие денег или повреждение индекса.

В `warhammer/llm.py` распознаются прямые и обёрнутые HF ошибки генерации JSON. Для всех схем, в том числе `Ranking`, `ContextCheck` и `Verification`, выполняется ограниченное восстановление: `json_schema` → `json_object` → JSON по инструкции без провайдерского `response_format`. В инструкции сохраняется схема; каждый ответ проходит прежнюю Pydantic-проверку и проверки допустимых ID. При ошибке генерации увеличивается бюджет вывода, максимум до 4096 токенов, без уменьшения большего заданного лимита. Невалидный ответ не попадает в кэш. Число попыток ограничено; постоянный сбой всё ещё показывается как ошибка, а не маскируется успешным ответом. Ошибки авторизации, баланса, лимитов и политики контента не запускают этот обход формата.

Чтобы получить исправление на Mac, останови Streamlit клавишами Ctrl+C и из каталога проекта выполни:

```bash
git pull --ff-only origin release/reviewed-v2
WARHAMMER_ENCODER=e5 python -m streamlit run app.py
```

Проверь в приложении Reranking («На чём специализируется Форкас-63?») и Corrective («Как Магнус Красный стал примархом Кровавых Ангелов?»), затем вкладки источников и Debug. Наличие ответа не гарантирует его содержательную корректность: сверь цитаты и исправление ложной предпосылки. Если ошибка останется, сохрани полный текст и этап запроса.

Повторная индексация и повтор benchmark для установки исправления не нужны. Архив финального benchmark не изменяется. Новая версия кода может сформировать другие ключи кэша и выполнить новые оплачиваемые API-вызовы для демо; это не удаляет прежние записи. Работоспособность восстановления проверена локально через HTTP-транспорт с воспроизведённой HF/Groq ошибкой и тестовыми ответами. Живой HF-инференс этим тестом не подтверждается.
