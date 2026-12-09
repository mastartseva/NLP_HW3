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
    value = header.strip()
    try:
        seconds = float(value)
    except ValueError:
        duration = re.fullmatch(r"(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value)
        if duration and any(duration.groups()):
            seconds = float(duration.group(1) or 0) * 60 + float(duration.group(2) or 0)
        else:
            try:
                deadline = parsedate_to_datetime(value)
                seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return 2.0
    return max(2.0, seconds) if math.isfinite(seconds) else 2.0


class InvalidLLMOutput(LLMError):
    category = "invalid_output"


def json_generation_error(exc):
    """Recognize direct and HF-wrapped generation failures, not arbitrary 400s."""
    detail = exc.response.text.casefold()
    return exc.code in {"tool_use_failed", "json_validate_failed"} or any(
        marker in detail for marker in (
            "failed to generate json", "failed to validate json",
            "json_validate_failed", "tool_use_failed",
        )
    )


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
        key_env = item.get("api_key_env", f"{group}_API_KEY") if alias != "ollama" else None
        free_env = item.get("free_env", f"{group}_FREE_CONFIRMED") if alias != "ollama" else None
        result[alias] = Model(actual, requested, key_env, free_env, item["json_mode"])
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
        self.concurrency_per_endpoint = concurrency
        self.endpoint_semaphores = {}
        self.retries = retries
        self.max_retry_wait = max_retry_wait
        self.clients = {}
        self.last_request = {}
        self.request_start_locks = {}
        self.rate_headers = {}
        self.blocked_aliases = set()
        self.blocked_retry_after = {}
        self.blocked_until = {}
        self.cooldown_path = None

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

    def endpoint_semaphore(self, endpoint):
        if endpoint not in self.endpoint_semaphores:
            self.endpoint_semaphores[endpoint] = asyncio.Semaphore(self.concurrency_per_endpoint)
        return self.endpoint_semaphores[endpoint]

    def set_cooldown_path(self, path: Path):
        self.cooldown_path = path
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                self.blocked_until = {key: float(value) for key, value in stored.items()}
                self.blocked_aliases.update(
                    key for key, until in self.blocked_until.items() if until > time.time()
                )
            except (OSError, ValueError, TypeError):
                self.blocked_until = {}

    def is_blocked(self, alias):
        until = self.blocked_until.get(alias)
        if until is not None:
            if until > time.time():
                return True
            self.blocked_until.pop(alias, None)
            self.blocked_aliases.discard(alias)
        return alias in self.blocked_aliases

    def block_alias(self, alias, retry_after, *, persist=False):
        self.blocked_aliases.add(alias)
        delay = max(2.0, float(retry_after or 60.0))
        self.blocked_retry_after[alias] = delay
        if persist and self.cooldown_path is not None:
            self.blocked_until[alias] = max(
                self.blocked_until.get(alias, 0.0), time.time() + delay
            )
            self.cooldown_path.parent.mkdir(parents=True, exist_ok=True)
            self.cooldown_path.write_text(
                canonical(self.blocked_until), encoding="utf-8"
            )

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
        strict_answer = (schema is Answer and alias in {"groq", "groq120", "hf20", "hf120"}
                         and spec.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"})
        allowed_ids = list(range(1, citation_count + 1)) if citation_count else []
        if schema is Answer and allowed_ids:
            ids = ", ".join(map(str, allowed_ids))
            system += f"\nВ citations разрешены только эти номера источников: {ids}. Не повторяй номера."
        # Keep the schema in the prompt even when provider-side JSON constraints
        # must be removed after a generation failure. Local validation stays on.
        if schema:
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

        async with self.endpoint_semaphore(spec.endpoint):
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
            recovering_format = False
            max_attempts = 2 + self.retries
            for attempt in range(max_attempts):
                length_retry = False
                format_retry = False
                if self.is_blocked(alias):
                    raise RetryLater(f"{alias}: маршрут временно пропущен после HTTP 429",
                                     self.blocked_retry_after.get(alias, 60.0)) from None
                retry_after = 2.0
                delay = (0.5 if alias in {"hf20", "hf120"} else 2.1) if alias != "ollama" else 0
                if delay:
                    start_lock = self.request_start_locks.setdefault(spec.endpoint, asyncio.Lock())
                    async with start_lock:
                        remaining = delay - (time.monotonic() - self.last_request.get(spec.endpoint, 0))
                        if remaining > 0:
                            await asyncio.sleep(remaining)
                        self.last_request[spec.endpoint] = time.monotonic()
                else:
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
                        headers = exc.response.headers
                        resets = [
                            headers.get("retry-after"),
                            headers.get("x-ratelimit-reset-tokens"),
                            headers.get("x-ratelimit-reset-requests"),
                        ]
                        waits = [retry_delay(value) for value in resets if value]
                        retry_after = max(waits) if waits else 60.0
                        self.block_alias(alias, retry_after, persist=True)
                        last_error = RetryLater(f"{alias}: достигнут лимит API (HTTP 429)", retry_after)
                        raise last_error from None
                    elif exc.status_code >= 500:
                        retry_after = retry_delay(exc.response.headers.get("retry-after"))
                        last_error = RetryLater(f"{alias}: временная ошибка API (HTTP {exc.status_code})", retry_after, "server_error")
                    elif (exc.status_code == 400 and schema is not None
                          and alias in {"groq", "groq120", "hf20", "hf120"}
                          and json_generation_error(exc)):
                        detail = f"code={exc.code}: {exc.response.text[:500]}"
                        last_error = InvalidLLMOutput(f"{alias}: HTTP 400 ({detail})")
                        mode = wire_request.get("response_format", {}).get("type")
                        if mode == "json_schema":
                            wire_request = {**wire_request, "response_format": {"type": "json_object"}}
                            format_retry = True
                        elif mode == "json_object":
                            wire_request = {k: v for k, v in wire_request.items() if k != "response_format"}
                            format_retry = True
                        recovering_format = recovering_format or format_retry
                        token_key = "max_completion_tokens" if alias in {"groq", "groq120"} else "max_tokens"
                        current_limit = int(wire_request.get(token_key, max_tokens))
                        wire_request = {**wire_request, token_key: max(current_limit, min(current_limit * 2, 4096))}
                    else:
                        detail = f"code={exc.code}: {exc.response.text[:500]}"
                        raise LLMError(f"{alias}: HTTP {exc.status_code} ({detail})") from None
                except APIConnectionError:
                    last_error = RetryLater(f"{alias}: ошибка соединения или тайм-аут", category="connection_error")
                except InvalidLLMOutput as exc:
                    last_error = exc
                    if schema and (attempt < self.retries or recovering_format):
                        format_retry = recovering_format
                        wire_request = {**wire_request, "messages": [
                            *request["messages"],
                            {"role": "user", "content": (
                                "Предыдущий ответ не прошёл проверку формата. Верни один полный JSON-объект "
                                "по схеме из системной инструкции. Без пояснений и Markdown. "
                                "Используй только данные исходного запроса и допустимые ID источников."
                            )},
                        ]}
                    if "пустой или незавершённый ответ (length)" in str(exc):
                        token_key = "max_completion_tokens" if alias in {"groq", "groq120"} else "max_tokens"
                        current_limit = int(wire_request.get(token_key, max_tokens))
                        if current_limit < 4096:
                            wire_request = {**wire_request, token_key: min(current_limit * 2, 4096)}
                            length_retry = True
                else:
                    self.cache.put(key, {"text": content, "input_tokens": input_tokens,
                                         "output_tokens": output_tokens,
                                         "latency": time.perf_counter() - started})
                    return value
                if ((attempt >= self.retries and not length_retry and not format_retry)
                        or attempt == max_attempts - 1
                        or retry_after > self.max_retry_wait):
                    raise last_error from None
                await asyncio.sleep(retry_after)
