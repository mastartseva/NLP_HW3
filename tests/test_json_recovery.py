"""Exercise HF's wrapped Groq JSON failure using real SDK response handling."""
import asyncio
import json
import sqlite3
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI

from warhammer.assistants import Assistant, ContextCheck, Ranking, Verification, citation_validator
from warhammer.core import Answer, Chunk, Hit, settings
from warhammer.llm import Cache, ContentFiltered, InvalidLLMOutput, LLM, LLMError, Model, RetryLater, Usage


JSON_FAILURE = {"error": {"message": "Upstream error from Groq: Failed to generate JSON. "
                          "Please adjust your prompt.", "code": 400,
                          "metadata": {"provider_name": "Groq"}}}


def success(value, finish="stop"):
    return httpx.Response(200, json={
        "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
        "choices": [{"index": 0, "finish_reason": finish, "message": {
            "role": "assistant", "content": json.dumps(value, ensure_ascii=False)}}],
    })


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr("warhammer.llm.asyncio.sleep", AsyncMock())
    requests, responses = [], []

    def handle(request):
        requests.append(json.loads(request.content))
        assert responses, "Unexpected extra retry"
        return responses.pop(0)

    def make(retries=1):
        spec = Model("https://example.test/v1", "openai/gpt-oss-20b", None, None, True)
        llm = LLM(Cache(tmp_path / "cache.sqlite3"), {"hf20": spec}, retries=retries)
        llm.clients["hf20"] = AsyncOpenAI(
            api_key="fixture", base_url=spec.endpoint, max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        return llm

    return make, requests, responses


@pytest.mark.parametrize("schema,value", [
    (Ranking, {"candidates": [{"id": 1, "score": 3}]}),
    (ContextCheck, {"evidence_id": 1, "sufficient": True, "next_query": "", "reason": "Есть ответ"}),
    (Verification, {"supported": True, "revised": {"answer": "Верно", "abstained": False, "citations": [1]}}),
])
def test_intermediate_json_failure_falls_back_and_caches_only_valid_result(harness, schema, value):
    make, requests, responses = harness
    responses.extend([httpx.Response(400, json=JSON_FAILURE), success(value)])

    async def run():
        async with make() as llm:
            usage = Usage()
            result = await llm.complete("hf20", "Проверь", {}, usage, schema, max_tokens=400)
            assert result == schema.model_validate(value)
            cached = await llm.complete("hf20", "Проверь", {}, usage, schema, max_tokens=400)
            assert cached == result
            assert usage.calls == 2 and usage.cache_hits == 1
    asyncio.run(run())
    assert requests[0]["response_format"]["type"] == "json_object"
    assert "response_format" not in requests[1]
    assert requests[1]["max_tokens"] == 800
    assert schema.__name__ in requests[1]["messages"][0]["content"]


def test_answer_can_recover_through_both_json_modes(harness):
    make, requests, responses = harness
    responses.extend([httpx.Response(400, json=JSON_FAILURE), httpx.Response(400, json=JSON_FAILURE),
                      success({"answer": "Верно", "abstained": False, "citations": [1]})])

    async def run():
        async with make() as llm:
            result = await llm.complete("hf20", "Ответь", {}, Usage(), Answer,
                                        citation_count=1, validate=citation_validator(1))
            assert result.citations == [1]
    asyncio.run(run())
    assert [r.get("response_format", {}).get("type") for r in requests] == ["json_schema", "json_object", None]
    assert "Answer" in requests[-1]["messages"][0]["content"]


@pytest.mark.parametrize("value", [
    {"candidates": [{"id": 1, "score": 99}]},
    {"candidates": [{"id": 2, "score": 3}]},
])
def test_reranker_still_rejects_bad_scores_and_unknown_ids(harness, value):
    make, requests, responses = harness
    responses.extend([httpx.Response(400, json=JSON_FAILURE), success(value), success(value)])
    chunk = Chunk(doc_id="d1", chunk_id="c1", title="Форкас-63", text="Производит оружие.",
                  char_start=0, char_end=18, position=0)

    async def run():
        async with make() as llm:
            assistant = Assistant("reranking", llm, None, settings().retrieval)
            with pytest.raises(InvalidLLMOutput):
                await assistant.rerank("Что производит Форкас-63?", [Hit(chunk=chunk)], Usage())
            with sqlite3.connect(llm.cache.path) as db:
                assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0
    asyncio.run(run())
    assert len(requests) == 3


@pytest.mark.parametrize("status,body,error", [
    (400, {"error": {"message": "Invalid model identifier", "code": "model_not_found"}}, LLMError),
    (401, {"error": {"message": "Invalid API key"}}, LLMError),
    (402, {"error": {"message": "Insufficient credits"}}, LLMError),
    (429, {"error": {"message": "Rate limit"}}, RetryLater),
    (400, {"error": {"code": "content_policy_violation", "message": "Blocked"}}, ContentFiltered),
])
def test_other_errors_never_disable_json_mode(harness, status, body, error):
    make, requests, responses = harness
    responses.append(httpx.Response(status, json=body))

    async def run():
        async with make() as llm:
            with pytest.raises(error):
                await llm.complete("hf20", "Проверь", {}, Usage(), Ranking)
    asyncio.run(run())
    assert len(requests) == 1


def test_repeated_generation_failures_are_bounded(harness):
    make, requests, responses = harness
    responses.extend(httpx.Response(400, json=JSON_FAILURE) for _ in range(3))

    async def run():
        async with make() as llm:
            with pytest.raises(InvalidLLMOutput, match="Failed to generate JSON"):
                await llm.complete("hf20", "Проверь", {}, Usage(), Ranking)
    asyncio.run(run())
    assert len(requests) == 2


@pytest.mark.parametrize("name,question,text,checks", [
    ("reranking", "На чём специализируется Форкас-63?", "Форкас-63 производит оружие.", [
        {"candidates": [{"id": 1, "score": 3}]},
    ]),
    ("corrective", "Что производят на этом мире?", "На этом мире производят оружие.", [
        {"evidence_id": 1, "sufficient": True, "next_query": "", "reason": "Прямой ответ"},
    ]),
])
def test_rag_answer_recovers_from_upstream_failure(harness, name, question, text, checks):
    make, requests, responses = harness
    answer = {"answer": "Оружие", "abstained": False, "citations": [1]}
    responses.extend([httpx.Response(400, json=JSON_FAILURE), success(checks[0]), success(answer)])
    if name == "corrective":
        responses.extend([httpx.Response(400, json=JSON_FAILURE),
                          success({"supported": True, "revised": answer})])
    chunk = Chunk(doc_id="d1", chunk_id="c1", title="Форкас-63", text=text,
                  char_start=0, char_end=len(text), position=0)

    class Retrieval:
        def hybrid(self, question, depth):
            return [Hit(chunk=chunk)]

    async def run():
        async with make() as llm:
            response = await Assistant(name, llm, Retrieval(), settings().retrieval).answer(question)
            assert response.answer == "Оружие"
            assert [source.chunk_id for source in response.sources] == ["c1"]
            assert not response.abstained
            assert not responses
            if name == "corrective":
                assert response.diagnostics["verified_initial_answer"] is True
    asyncio.run(run())


def test_invalid_json_is_retried_with_format_instruction(harness):
    make, requests, responses = harness
    responses.extend([success({"candidates": "wrong type"}),
                      success({"candidates": [{"id": 1, "score": 3}]})])

    async def run():
        async with make() as llm:
            result = await llm.complete("hf20", "Проверь", {}, Usage(), Ranking)
            assert result.candidates[0].score == 3
    asyncio.run(run())
    assert len(requests[1]["messages"]) == 3
    assert "проверку формата" in requests[1]["messages"][-1]["content"]


def test_prompt_fallback_can_repair_a_locally_invalid_response(harness):
    make, requests, responses = harness
    responses.extend([httpx.Response(400, json=JSON_FAILURE),
                      success({"candidates": "invalid"}),
                      success({"candidates": [{"id": 1, "score": 2}]})])

    async def run():
        async with make() as llm:
            result = await llm.complete("hf20", "Проверь", {}, Usage(), Ranking)
            assert result.candidates[0].score == 2
    asyncio.run(run())
    assert len(requests) == 3
    assert "response_format" not in requests[-1]
    assert "проверку формата" in requests[-1]["messages"][-1]["content"]
