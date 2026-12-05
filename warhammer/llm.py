import asyncio
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import yaml
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .core import ROOT, Answer, canonical, fingerprint


class LLMError(RuntimeError):
    category = "provider_error"


class ProviderUnavailable(LLMError):
    pass


class ContentFiltered(LLMError):
    category = "content_filter"


class RetryLater(LLMError):
    def __init__(self, message, retry_after=None, category="rate_limit"):
        self.category = category
        super().__init__(message)
        self.retry_after = retry_after


def retry_delay(header):
    if not header:
        return 2.0
    try:
        seconds = float(header)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(header)
            seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 2.0
    return max(2.0, seconds) if math.isfinite(seconds) else 2.0


class InvalidLLMOutput(LLMError):
    category = "invalid_output"


@dataclass(frozen=True)
class Model:
    endpoint: str
    model: str
    key_env: str | None
    free_env: str | None
    json_mode: bool
    json_schema: bool = False

    def credentials(self):
        if self.free_env and os.getenv(self.free_env, "").lower() != "true":
            raise ProviderUnavailable(f"Бесплатный режим не подтверждён: {self.free_env}")
        key = os.getenv(self.key_env, "") if self.key_env else "ollama"
        if not key:
            raise ProviderUnavailable(f"Заполните локальный .env: {self.key_env}")
        return key

    def identity(self):
        info = {"endpoint": self.endpoint, "model": self.model, "json_mode": self.json_mode}
        if self.json_schema:
            info["json_schema"] = True
        return info


LOCAL_QWEN = Model("http://127.0.0.1:18083/v1", "qwen2.5-1.5b-instruct-q4_k_m", None, None,
                   json_mode=True, json_schema=True)


def models():
    aliases = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
    result = {}
    for alias, item in aliases.items():
        endpoint, group = item["endpoint"], item["group"]
        actual = os.getenv(f"{group}_BASE_URL", endpoint).rstrip("/")
        if actual != endpoint and not (alias == "ollama" and actual == "http://127.0.0.1:11434/v1"):
            raise ValueError(f"Эндпоинт {group} должен соответствовать провайдеру из конфигурации")
        requested = os.getenv(item["model_env"], item["default"])
        if requested not in item["allowed"]:
            raise ValueError(f"Модель {alias} отсутствует в списке configs/models.yaml")
        result[alias] = Model(actual, requested, f"{group}_API_KEY" if alias != "ollama" else None,
                              f"{group}_FREE_CONFIRMED" if alias != "ollama" else None, item["json_mode"])
    return result


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class Cache:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def get(self, key):
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, canonical(value)))


def parse(text, schema):
    cleaned = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S | re.I)
    if fenced:
        cleaned = fenced[1].strip()
    try:
        return schema.model_validate_json(cleaned)
    except ValidationError as exc:
        raise InvalidLLMOutput(f"Не прошла схема {schema.__name__}: {exc.error_count()} ошибок") from None


def prompt(name):
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


class LLM:
    def __init__(self, cache: Cache, aliases=None, namespace="interactive", concurrency=1, retries=1,
                 max_retry_wait=20):
        self.aliases = models() if aliases is None else aliases
        self.namespace = namespace
        self.cache = cache
        self.semaphore = asyncio.Semaphore(concurrency)
        self.retries = retries
        self.max_retry_wait = max_retry_wait
        self.clients = {}
        self.last_request = {}
        self.rate_headers = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        for client in self.clients.values():
            await client.close()

    def client(self, alias):
        spec = self.aliases[alias]
        if alias not in self.clients:
            self.clients[alias] = AsyncOpenAI(api_key=spec.credentials(), base_url=spec.endpoint,
                                              timeout=45, max_retries=0)
        return self.clients[alias]

    async def inspect_model(self, alias):
        spec = self.aliases[alias]
        try:
            response = await self.client(alias).models.list()
        except APIStatusError as exc:
            raise LLMError(f"{alias}: список моделей, HTTP {exc.status_code}") from None
        except APIConnectionError:
            raise LLMError(f"{alias}: список моделей недоступен по сети") from None
        if spec.model not in {entry.id for entry in response.data}:
            raise ProviderUnavailable(f"{alias}: аккаунт не видит модель {spec.model}")
        return spec.model

    async def complete(self, alias, system, payload, usage: Usage, schema: type[BaseModel] | None = None,
                       temperature=0., max_tokens=1024, top_p=1., validate=None, force=False,
                       citation_count: int | None = None):
        spec = self.aliases[alias]
        strict_answer = (schema is Answer and alias in {"groq", "groq120"}
                         and spec.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"})
        allowed_ids = list(range(1, citation_count + 1)) if citation_count else []
        if schema is Answer and allowed_ids:
            ids = ", ".join(map(str, allowed_ids))
            system += f"\nВ citations разрешены только эти номера источников: {ids}. Не повторяй номера."
        if schema and not strict_answer:
            system += "\nВерни один JSON-объект по схеме.\n" + canonical(schema.model_json_schema())
        request = {
            "model": spec.model,
            "temperature": temperature,
            "top_p": top_p,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": canonical(payload)}],
        }
        if alias in {"groq", "groq120"}:
            request["max_completion_tokens"] = max_tokens
            request["reasoning_effort"] = "low"
            request["extra_body"] = {"service_tier": "on_demand"}
        else:
            request["max_tokens"] = max_tokens
            request["presence_penalty"] = 0
        if strict_answer:
            definition = Answer.model_json_schema()
            definition["required"] = list(definition["properties"])
            definition["additionalProperties"] = False
            if allowed_ids:
                citations = definition["properties"]["citations"]
                citations["items"]["enum"] = allowed_ids
                citations["maxItems"] = len(allowed_ids)
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "Answer", "strict": True, "schema": definition},
            }
        elif schema and spec.json_schema:
            definition = schema.model_json_schema()
            definition["required"] = list(definition["properties"])
            if schema is Answer and citation_count is not None:
                citations = definition["properties"]["citations"]
                citations["maxItems"] = citation_count
                if allowed_ids:
                    citations["items"]["enum"] = allowed_ids
            request["response_format"] = {
                "type": "json_schema", "json_schema": {"name": schema.__name__, "schema": definition},
            }
        elif schema and spec.json_mode:
            request["response_format"] = {"type": "json_object"}
        key = fingerprint({"namespace": self.namespace, "provider": spec.identity(), "request": request})

        def decode(content):
            value = parse(content, schema) if schema else content.strip()
            if validate:
                validate(value)
            return value

        async with self.semaphore:
            cached = None if force else self.cache.get(key)
            if cached:
                try:
                    value = decode(cached["text"])
                except InvalidLLMOutput:
                    pass
                else:
                    usage.cache_hits += 1
                    return value
            client = self.client(alias)
            last_error = None
            wire_request = request
            for attempt in range(1 + self.retries):
                retry_after = 2.0
                delay = 2.05 if alias in {"groq", "groq120"} else 0
                if delay:
                    remaining = delay - (time.monotonic() - self.last_request.get(spec.endpoint, 0))
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                self.last_request[spec.endpoint] = time.monotonic()
                usage.calls += 1
                started = time.perf_counter()
                try:
                    raw = await client.chat.completions.with_raw_response.create(**wire_request)
                    self.rate_headers[alias] = {k: v for k, v in raw.headers.items()
                                                if k.lower().startswith("x-ratelimit-")}
                    reply = raw.parse()
                    tokens = reply.usage
                    input_tokens = (tokens.prompt_tokens or 0) if tokens else 0
                    output_tokens = (tokens.completion_tokens or 0) if tokens else 0
                    usage.input_tokens += input_tokens
                    usage.output_tokens += output_tokens
                    if not reply.choices:
                        raise InvalidLLMOutput(f"{alias}: отсутствует ответ")
                    choice = reply.choices[0]
                    if choice.finish_reason == "content_filter":
                        raise ContentFiltered(f"{alias}: провайдер отфильтровал ответ")
                    content = choice.message.content
                    if choice.finish_reason not in {None, "stop"} or not content or not content.strip():
                        raise InvalidLLMOutput(f"{alias}: пустой или незавершённый ответ ({choice.finish_reason})")
                    value = decode(content)
                except APIStatusError as exc:
                    if exc.code in {"content_filter", "content_policy_violation"}:
                        raise ContentFiltered(f"{alias}: запрос отклонён фильтром провайдера") from None
                    if exc.status_code == 429:
                        retry_after = retry_delay(exc.response.headers.get("retry-after"))
                        last_error = RetryLater(f"{alias}: достигнут лимит API (HTTP 429)", retry_after)
                    elif exc.status_code >= 500:
                        retry_after = retry_delay(exc.response.headers.get("retry-after"))
                        last_error = RetryLater(f"{alias}: временная ошибка API (HTTP {exc.status_code})", retry_after, "server_error")
                    elif (exc.status_code == 400 and schema is not None
                          and alias in {"groq", "groq120"}
                          and exc.code in {"tool_use_failed", "json_validate_failed"}):
                        last_error = InvalidLLMOutput(f"{alias}: не удалось сформировать JSON ({exc.code})")
                        if strict_answer and allowed_ids:
                            wire_request = {**request, "response_format": {"type": "json_object"}}
                    else:
                        raise LLMError(f"{alias}: HTTP {exc.status_code}") from None
                except APIConnectionError:
                    last_error = RetryLater(f"{alias}: ошибка соединения или тайм-аут", category="connection_error")
                except InvalidLLMOutput as exc:
                    last_error = exc
                else:
                    self.cache.put(key, {"text": content, "input_tokens": input_tokens,
                                         "output_tokens": output_tokens,
                                         "latency": time.perf_counter() - started})
                    return value
                if attempt == self.retries or retry_after > self.max_retry_wait:
                    raise last_error from None
                await asyncio.sleep(retry_after)
