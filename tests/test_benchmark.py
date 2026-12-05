import asyncio

import pytest
from pydantic import ValidationError

from warhammer.assistants import REGISTRY, Assistant, Ranking
from warhammer.core import ROOT, Answer, Chunk, Hit, Response, settings
from warhammer.datasets import Draft, Evidence, NumericOperation, as_example, deduplicate, split_examples
from warhammer.experiment import Run, evaluate, report
from warhammer.llm import Cache, InvalidLLMOutput, Model, ProviderUnavailable, RetryLater, parse
from warhammer.metrics import exact_match, has_unit, numeric_value, retrieval_metrics, score, token_f1

CHUNK = Chunk(doc_id="d1", chunk_id="c1", title="Фенрис", position=0, char_start=0, char_end=27,
              text="На Фенрисе живут два зверя.")
FACT = as_example("factqa", Draft(question="На каком мире живут звери?", gold_answer="Фенрис",
                                  evidence=[Evidence(chunk_id="c1", quote="На Фенрисе живут два зверя.")]),
                  {"c1": CHUNK}, {})


def test_answer_and_retrieval_metrics():
    assert exact_match("  Ёж! ", ["еж"]) == 1
    assert token_f1("Синие крылья", ["Большие синие крылья"]) == pytest.approx(.8)
    result = retrieval_metrics(["b", "a", "a", "d"], {"a", "c"}, ks=(2,))
    assert result["mrr"] == .5
    assert result["recall@2"] == result["precision@2"] == .5
    assert result["ndcg@2"] == pytest.approx(.3868528)
    assert retrieval_metrics([], set()) == {}
    assert retrieval_metrics([], {"a"})["mrr"] == 0.


def test_numeric_metrics():
    assert numeric_value("−1 234,5 лет")[0] == -1234.5
    assert numeric_value("12-й поход")[0] == 12
    assert numeric_value("X")[0] == 10
    assert numeric_value("Ответ: VI-й легион")[0] == 6
    assert numeric_value("В 40-м тысячелетии ответ — 3 луны") == (3, "луны")
    assert numeric_value("Было 13 легионов. Ответ: VI-й легион")[0] == 6
    assert numeric_value("От 3 до 5 км")[0] == 3
    assert numeric_value("I have no evidence")[0] is None
    assert numeric_value("IIII")[0] is None
    assert numeric_value("789.М35")[0] == 789
    assert numeric_value("В сведениях пробел")[0] is None
    assert has_unit("лет после войны", "год|года|лет")
    assert not has_unit("летописей", "лет")
    numeric = as_example("numericqa", Draft(question="Сколько зверей живёт в мире?", gold_answer="2",
                                           gold_number=2, unit="зверя|зверей", evidence=FACT.evidence),
                         {"c1": CHUNK}, {})
    output = Response(assistant_id="mock", question=numeric.question, answer="2 зверя", abstained=False)
    assert score(numeric, output) == {"numeric_em": 1, "numeric_extraction": 1, "mae": 0, "unit_accuracy": 1}
    assert score(numeric, output.model_copy(update={"answer": "Не знаю", "abstained": True})) == {
        "numeric_em": 0, "numeric_extraction": 0, "unit_accuracy": 0}
    distance = numeric.model_copy(update={"gold_number": 4.5, "unit": "км|километра", "tolerance": 0.05})
    for answer, exact, unit in [("4,55 км", 1, 1), ("4,56 км", 0, 1), ("4,5 м", 1, 0),
                                ("40 измерений. Ответ: 4,5 километра", 1, 1)]:
        values = score(distance, output.model_copy(update={"answer": answer}))
        assert (values["numeric_em"], values["unit_accuracy"]) == (exact, unit)


def test_dataset_schema_evidence_operation_and_split():
    with pytest.raises(ValidationError, match="MultiHopQA"):
        as_example("multihopqa", Draft.model_validate(FACT.model_dump()), {"c1": CHUNK}, {})
    operation = NumericOperation(operation="subtract", operands=["XIII", "I"])
    assert operation.calculate(["XIII и I"]) == 12
    with pytest.raises(ValueError, match="операнд"):
        operation.calculate(["только 1"])
    alias = FACT.model_copy(update={"id": "other", "question": FACT.question.upper()})
    assert deduplicate([FACT, alias]) == ([FACT], [alias])
    alias = alias.model_copy(update={"question": "В какой системе обитают люди?"})
    parts = split_examples([FACT, alias], 42, .3)
    assert len({item.split for item in parts}) == 1


def test_json_cache_and_free_gate(tmp_path, monkeypatch):
    assert parse('```json\n{"answer":"Да","abstained":false}\n```', Answer).answer == "Да"
    with pytest.raises(InvalidLLMOutput):
        parse('{"answer": "", "abstained": false}', Answer)
    with pytest.raises(InvalidLLMOutput):
        parse("текст вместо JSON", Answer)
    cache = Cache(tmp_path / "cache.sqlite3")
    assert cache.get("test") is None
    cache.put("test", {"text": "ответ"})
    assert Cache(cache.path).get("test") == {"text": "ответ"}
    monkeypatch.setenv("CHECK_KEY", "mock-value")
    spec = Model("https://example.org", "test", "CHECK_KEY", "FREE_CHECK", True)
    with pytest.raises(ProviderUnavailable, match="FREE_CHECK"):
        spec.credentials()
    monkeypatch.setenv("FREE_CHECK", "true")
    assert spec.credentials() == "mock-value"


def test_groq_answer_uses_strict_nonempty_schema(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from httpx import Request, Response as HTTPResponse
    from openai import BadRequestError

    from warhammer.llm import LLM, Usage

    spec = Model("https://example.org", "openai/gpt-oss-20b", None, None, True)
    llm = LLM(Cache(tmp_path / "cache.sqlite3"), aliases={"groq": spec})
    message = SimpleNamespace(content='{"answer":"Нет сведений","abstained":true,"citations":[]}')
    parsed = SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=message)])
    raw = SimpleNamespace(headers={}, parse=lambda: parsed)
    create = AsyncMock(return_value=raw)
    completions = SimpleNamespace(with_raw_response=SimpleNamespace(create=create))
    monkeypatch.setattr(llm, "client", lambda alias: SimpleNamespace(chat=SimpleNamespace(completions=completions)))

    result = asyncio.run(llm.complete("groq", "Ответь", {"question": "Вопрос"}, Usage(), Answer,
                                      citation_count=2))
    assert result.answer == "Нет сведений"
    format_arg = create.call_args.kwargs["response_format"]
    assert format_arg["type"] == "json_schema" and format_arg["json_schema"]["strict"] is True
    schema = format_arg["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"answer", "abstained", "citations"}
    assert schema["properties"]["answer"]["minLength"] == 1
    assert schema["properties"]["citations"]["items"]["enum"] == [1, 2]
    assert schema["properties"]["citations"]["maxItems"] == 2

    generation_error = BadRequestError(
        "Structured generation failed",
        response=HTTPResponse(400, request=Request("POST", spec.endpoint)),
        body={"code": "tool_use_failed"},
    )
    create.side_effect = generation_error
    llm.retries = 0
    llm.last_request.clear()
    with pytest.raises(InvalidLLMOutput, match="tool_use_failed"):
        asyncio.run(llm.complete("groq", "Ответь", {"question": "Вопрос"}, Usage(), Answer, force=True))
    create.side_effect = [generation_error, raw]
    llm.retries = 1
    llm.last_request.clear()
    monkeypatch.setattr("warhammer.llm.asyncio.sleep", AsyncMock())
    asyncio.run(llm.complete("groq", "Ответь", {"question": "Вопрос"}, Usage(), Answer,
                             force=True, citation_count=2))
    attempted, fallback = [call.kwargs for call in create.call_args_list[-2:]]
    assert attempted["response_format"]["type"] == "json_schema"
    assert fallback["response_format"]["type"] == "json_object"
    assert ": 1, 2." in fallback["messages"][0]["content"]


class MockRetrieval:
    def dense(self, question, k):
        return [Hit(chunk=CHUNK, scores={"dense": .5})]

    def hybrid(self, question, k):
        return self.dense(question, k)


class MockLLM:
    def __init__(self):
        self.schemas = []

    async def complete(self, alias, system, payload, usage, schema, validate=None, **kwargs):
        self.schemas.append(schema.__name__)
        usage.calls += 1
        if schema.__name__ == "Answer":
            value = Answer(answer="Фенрис", abstained=False, citations=[1] if "context" in payload else [])
        elif schema is Ranking:
            value = Ranking.model_validate({"candidates": [{"id": c["id"], "score": 3} for c in payload["candidates"]]})
        else:
            data = {
                "Bridge": {"source_id": 1, "anchor": "Фенрис", "next_query": "Фенрис Леман Русс"},
                "Hop": {"done": len(payload.get("queries", [])) > 1, "next_query": "Фенрис Леман Русс", "bridge": "Фенрис"},
                "WorldLink": {"supported": False, "mention": "", "quote": ""},
                "ContextCheck": {"sufficient": self.schemas.count("ContextCheck") > 1, "evidence_id": 1,
                                 "next_query": "Фенрис Волки", "reason": "проверка фрагмента"},
                "Verification": {"supported": False, "revised": {"answer": "Фенрис", "abstained": False, "citations": [1]}},
                "Judgment": {"correctness": 1, "completeness": 1., "answer_relevance": 1.,
                             "supported_claims": 1, "unsupported_claims": 0, "contradicted_claims": 0,
                             "hallucination": False, "correct_abstention": False, "false_premise_detected": False,
                             "explanation": "Эталон"},
            }
            value = schema.model_validate(data[schema.__name__])
        if validate:
            validate(value)
        return value


@pytest.mark.parametrize("name, calls, searches", [
    ("baseline-groq", 1, 0), ("baseline-cloudru", 1, 0), ("naive", 1, 1), ("hybrid", 1, 1),
    ("reranking", 2, 1), ("multihop", 3, 2), ("corrective", 4, 2),
])
def test_registry_end_to_end_with_mock_llm(name, calls, searches):
    assert len(REGISTRY) == 7
    assistant = Assistant(name, MockLLM(), MockRetrieval(), settings().retrieval)
    result = asyncio.run(assistant.answer(FACT.question))
    assert result.answer == "Фенрис"
    assert result.calls == calls
    assert len(result.queries) == searches
    assert bool(result.sources) == bool(searches)


@pytest.mark.parametrize("case", ["normal", "planner_error", "locative_fallback"])
def test_multihop_retains_bridge_and_promotes_follow_up_evidence(case):
    first = Hit(chunk=CHUNK)
    proof_text = "На Фенрисе мегазауриды обитают на континенте Асахейм."
    padding = "Изучены исторические документы. " * 40
    evidence = Hit(chunk=CHUNK.model_copy(update={"doc_id": "d2", "chunk_id": "c2", "title": "География",
                                                   "text": padding + proof_text + padding}))
    distractors = [Hit(chunk=CHUNK.model_copy(update={"chunk_id": f"filler-{i}", "text": padding}))
                   for i in range(9)]

    class Retrieval:
        def hybrid(self, question, k):
            return [first] if question.startswith("Где") else distractors + [evidence]

    class Planner(MockLLM):
        async def complete(self, alias, system, payload, usage, schema, validate=None, **kwargs):
            if schema.__name__ == "Answer":
                if payload["question"] == "Куда занесло героя?":
                    assert case == "locative_fallback"
                    reply = Answer(answer="Фенрис", abstained=False, citations=[1])
                    validate(reply)
                    return reply
                assert [item["title"] for item in payload["context"]][:2] == [
                    "Фенрис", "Фенрис" if case == "planner_error" else "География"]
                return await super().complete(alias, system, payload, usage, schema, validate, **kwargs)
            if schema.__name__ == "Bridge":
                plan = (schema(source_id=0, anchor="", next_query="") if case == "locative_fallback"
                        else schema(source_id=1, anchor="Фенрис", next_query="Фенрис континент мегазауриды"))
            else:
                assert proof_text in payload["candidates"][9]["text"]
                assert payload["known_evidence"][0]["title"] == "Фенрис"
                if case == "planner_error":
                    raise InvalidLLMOutput("test format failure")
                plan = schema(done=True, next_query="", bridge="", anchor="", evidence_ids=[10])
            validate(plan)
            return plan

    assistant = Assistant("multihop", Planner(), Retrieval(), settings().retrieval)
    result = asyncio.run(assistant.answer("Где находится континент с мегазауридами в месте, куда занесло героя?"))
    assert result.context[0].chunk.chunk_id == "c1"
    if case == "planner_error":
        assert result.diagnostics["stop"] == "planner_format_error"
    else:
        second = result.context[1].chunk
        assert second.chunk_id == "c2" and proof_text in second.text
        assert second.text == evidence.chunk.text[second.char_start:second.char_end]
        assert result.retrieved[1].chunk.text == evidence.chunk.text
        assert result.diagnostics["stop"] == "sufficient_evidence"


@pytest.mark.parametrize("correction", ["world", "fallback_world", "no_world", "fabricated_quote"])
def test_multihop_checks_world_before_follow_up(correction):
    question = "Как назывался в древности мир, где работает маяк?"
    intermediate = "Как называется мир, где работает маяк?"
    if correction == "fallback_world":
        question = "Как называлась в древности планета, на которой работает маяк?"
        intermediate = "Как называется планета, на которой работает маяк?"
    follow_up = f"Элиде {question.split(',')[0]}"
    passage = "Маяк работает в горах Туманных на планете Элиде."
    source = Hit(chunk=CHUNK.model_copy(update={"text": passage}))
    incomplete = Hit(chunk=CHUNK.model_copy(update={"chunk_id": "incomplete", "text": "Маяк в горах Туманных."}))

    class Retrieval:
        def hybrid(self, query, k):
            assert "Туманных" not in query
            if correction == "fallback_world" and query == question:
                return [incomplete]
            return [source]

    class Planner(MockLLM):
        async def complete(self, alias, system, payload, usage, schema, validate=None, **kwargs):
            if schema.__name__ == "Bridge":
                assert payload["intermediate_question"] == intermediate
                if payload["candidates"][0]["text"] == incomplete.chunk.text:
                    return schema(source_id=0, anchor="", next_query="")
                if not payload["rejected_anchor"]:
                    return schema(source_id=1, anchor="Туманных", next_query="Туманных древнее название")
                assert payload["rejected_anchor"] == "Туманных"
                if correction == "no_world":
                    return schema(source_id=0, anchor="", next_query="")
                return schema(source_id=1, anchor="Элида", next_query="Элида древнее название")
            if schema.__name__ == "WorldLink":
                if payload["anchor"] == "Туманных":
                    return schema(supported=False, mention="", quote="")
                quote = "Маяк работает на планете Элиде." if correction == "fabricated_quote" else passage
                return schema(supported=True, mention="Элиде", quote=quote)
            assert correction in {"world", "fallback_world"}
            if schema.__name__ == "Hop":
                assert payload["queries"][-1] == follow_up
                return schema(done=True, next_query="", bridge="", evidence_ids=[1])
            return await super().complete(alias, system, payload, usage, schema, validate, **kwargs)

    assistant = Assistant("multihop", Planner(), Retrieval(), settings().retrieval)
    result = asyncio.run(assistant.answer(question))
    assert result.abstained == (correction not in {"world", "fallback_world"})
    if not result.abstained:
        searches = [question, intermediate] if correction == "fallback_world" else [question]
        assert result.queries == searches + [follow_up]
        assert result.diagnostics["hops"][len(searches) - 1]["bridge"] == passage
    else:
        assert result.queries == [question, intermediate]
        assert result.diagnostics["stop"] == "unresolved_world"


def test_runner_resumes_and_reports(tmp_path):
    cfg = settings()
    llm = MockLLM()
    store = Run(tmp_path / "state.sqlite3")
    info = {"id": "mock", "judge": "primary", "assistant_ids": ["naive", "baseline-groq"],
            "example_counts": {"factqa": 1}, "calibration_fraction": 0}
    asyncio.run(evaluate(llm, cfg, MockRetrieval(), store, info, [FACT]))
    assert len(llm.schemas) == 4
    asyncio.run(evaluate(llm, cfg, MockRetrieval(), store, info, [FACT]))
    assert len(llm.schemas) == 4
    result = report(store.rows(info["id"]), info, tmp_path / "results")
    naive = next(row for row in result if row["assistant"] == "naive" and row["dataset"] == "factqa")
    baseline = next(row for row in result if row["assistant"] == "baseline-groq" and row["dataset"] == "factqa")
    assert naive["accuracy"] == naive["doc_recall@1"] == 1
    assert "doc_recall@1" not in baseline
    comparison = (tmp_path / "results/comparison.csv").read_text()
    assert "MultiHop Exact Match,MultiHop Joint Evidence Recall" in comparison


def test_streamlit_starts_without_cloud(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from warhammer.core import write_json

    monkeypatch.setattr("warhammer.__main__.DATA", tmp_path)
    write_json(tmp_path / "results/nested/run/summary.json",
               [{"assistant": "multihop", "dataset": "multihopqa", "em": 1.0}])
    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "Warhammer 40K — RAG Research Platform"
    assert len(app.selectbox[0].options) == 7
    assert [tab.label for tab in app.tabs] == ["QA Assistant", "Compare", "Benchmark Results", "Debug"]
    assert "nested/run" in next(box for box in app.selectbox if box.label == "Прогон").options
    assert "em" in next(box for box in app.selectbox if box.label == "Показатель").options
    app.button[0].click().run()
    assert not app.exception
    assert "Введите вопрос" in app.info[0].value

    (tmp_path / "results/nested/run/summary.json").write_text("{")
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed/statistics.json").write_text("[]")
    app.run()
    assert not app.exception
    assert any("Статистика корпуса" in warning.value for warning in app.warning)
    assert any("прочитать отчёт" in warning.value for warning in app.warning)


def test_resume_from_judge_quota(tmp_path):
    from warhammer.experiment import blind_reviews, human_agreement
    from warhammer.core import write_json, write_jsonl

    class OneQuotaFailure(MockLLM):
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            if schema.__name__ == "Judgment" and self.schemas == ["Answer"]:
                self.schemas.append("429")
                raise RetryLater("quota")
            return await super().complete(alias, system, payload, usage, schema, **kwargs)

    cfg = settings()
    llm = OneQuotaFailure()
    info = {"id": "quota", "judge": "primary", "assistant_ids": ["naive"],
            "example_counts": {"factqa": 1}, "calibration_fraction": 0}
    write_json(tmp_path / "manifest.json", info)
    store = Run(tmp_path / "observations.sqlite3")
    asyncio.run(evaluate(llm, cfg, MockRetrieval(), store, info, [FACT]))
    assert store.get("quota", "naive", FACT.id)["response"]["answer"] == "Фенрис"
    asyncio.run(evaluate(llm, cfg, MockRetrieval(), store, info, [FACT]))
    assert llm.schemas == ["Answer", "429", "Judgment"]
    reviews, _ = blind_reviews(tmp_path, 1)
    assert len(reviews) == 1 and set(reviews[0]).isdisjoint({"assistant", "judge_correctness"})
    reviews[0]["human_correctness"] = 0
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, reviews)
    result = human_agreement(tmp_path, labels, 1)
    assert result["n"] == 1 and result["agreement"] == 0.


def test_groq_quota_does_not_stop_cloudru(tmp_path):
    class GroqBlocked(MockLLM):
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            if alias == "groq":
                raise RetryLater("quota", retry_after=90)
            return await super().complete(alias, system, payload, usage, schema, **kwargs)

    info = {"id": "quota", "judge": "none", "assistant_ids": ["baseline-groq", "baseline-cloudru"],
            "example_counts": {"factqa": 1}, "calibration_fraction": 0}
    store = Run(tmp_path / "quota.sqlite3")
    asyncio.run(evaluate(GroqBlocked(), settings(), MockRetrieval(), store, info, [FACT]))
    assert store.get("quota", "baseline-groq", FACT.id)["error"]["retry_after_seconds"] == 90
    assert store.get("quota", "baseline-cloudru", FACT.id)["status"] == "complete"


def test_multihop_preview_does_not_clip_selected_evidence():
    proof = "Земля — древнее название этого мира."
    passage = proof + " Другие сведения." * 30
    second = Hit(chunk=CHUNK.model_copy(update={"chunk_id": "c2", "text": passage}))
    assistant = Assistant("multihop", MockLLM(), MockRetrieval(), settings().retrieval)
    chosen = assistant.fit_context([Hit(chunk=CHUNK), second], {"c1": (0, 27), "c2": (45, 100)})
    assert chosen[1].chunk.text.startswith(proof)


def test_semantic_deduplication():
    from types import SimpleNamespace

    import numpy as np

    from warhammer.datasets import semantic_deduplicate

    class Encode:
        cfg = SimpleNamespace(dimension=2)

        @staticmethod
        def encode(questions, task):
            assert task == "paraphrase"
            return np.array([[0., 1.] if "Отличие" in text else [1., 0.] for text in questions])

    paraphrase = FACT.model_copy(update={"question": "Совсем другой синтаксис, тот же смысл.", "id": "b"})
    unique = FACT.model_copy(update={"question": "Отличие другой сути вопроса.", "id": "c"})
    assert semantic_deduplicate([FACT, paraphrase, unique], Encode(), batch_size=1) == ([FACT, unique], [paraphrase])


def test_multihop_quote_in_overlapping_chunk():
    second = CHUNK.model_copy(update={"doc_id": "d2", "chunk_id": "c2", "text": "Волки охраняют горы."})
    draft = Draft(question="Что охраняют обитатели Фенриса?", gold_answer="Горы", gold_points=["Волки", "Горы"],
                  reasoning_steps=["Найти обитателей", "Проверить, что они охраняют"],
                  evidence=[*FACT.evidence, Evidence(chunk_id="c2", quote=second.text)])
    example = as_example("multihopqa", draft, {"c1": CHUNK, "c2": second}, {})
    duplicate = second.model_copy(update={"chunk_id": "adjacent"})
    response = Response(assistant_id="mock", question=example.question, answer="Горы", abstained=False,
                        context=[Hit(chunk=CHUNK), Hit(chunk=duplicate)])
    result = score(example, response, has_retrieval=True)
    assert result["evidence_recall"] == .5 and result["joint_evidence_recall"] == 0
    assert result["context_quote_recall"] == result["all_context_quotes"] == 1
    response.context.pop()
    result = score(example, response, has_retrieval=True)
    assert result["context_quote_recall"] == .5 and result["all_context_quotes"] == 0


def test_streamlit_search_answer_debug_and_compare(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("warhammer.__main__.DATA", tmp_path)
    monkeypatch.setattr("warhammer.__main__.CACHE", tmp_path / "ui.sqlite3")
    monkeypatch.setattr("warhammer.__main__.setup_retrieval", lambda _: MockRetrieval())
    monkeypatch.setattr("warhammer.llm.Model.credentials", lambda _: "fixture")
    monkeypatch.setattr("warhammer.llm.LLM.complete", MockLLM().complete)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    app.text_area[0].input("Где живут волки?")
    click("Найти источники без LLM")
    assert app.session_state["local_search"][1] == [CHUNK]
    assert CHUNK.text in [item.value for item in app.text]
    click("Получить ответ")
    assert app.session_state["response"].answer == "Фенрис"
    assert app.session_state["response"].sources == [CHUNK]
    assert "Контекст, переданный модели" in [item.label for item in app.expander]
    assert "local_search" not in app.session_state
    app.text_area[1].input("Где живут волки?")
    click("Сравнить")
    compared = app.session_state["comparison"]
    assert set(compared) == {"naive", "multihop"}
    assert all(item.answer == "Фенрис" for item in compared.values())
    app.text_area[0].input(" ")
    click("Получить ответ")
    assert "response" not in app.session_state


def test_streamlit_local_rag_calls_model_and_keeps_cloud_baselines(monkeypatch, tmp_path):
    import json
    import threading
    from dataclasses import replace
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from warhammer.llm import LOCAL_QWEN

    requests = []

    class ChatHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            answer = {"answer": "Фенрис", "abstained": False, "citations": [1]}
            payload = json.dumps({"id": "local-ci", "object": "chat.completion", "created": 1,
                                  "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": json.dumps(answer)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    st.cache_resource.clear()
    try:
        model = replace(LOCAL_QWEN, endpoint=f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setattr("warhammer.llm.LOCAL_QWEN", model)
        monkeypatch.setattr("warhammer.__main__.CACHE", tmp_path / "ui.sqlite")
        monkeypatch.setattr("warhammer.__main__.setup_retrieval", lambda _: MockRetrieval())
        for group in ("GROQ", "CLOUDRU"):
            monkeypatch.setenv(f"{group}_FREE_CONFIRMED", "false")
        app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
        app.toggle[0].set_value(True)
        app.selectbox[0].set_value("hybrid")
        app.text_area[0].input(FACT.question)

        def submit():
            next(b for b in app.button if b.label == "Получить ответ").click().run()

        submit()
        assert not app.exception and not app.error
        response = app.session_state["response"]
        assert response.answer == "Фенрис" and response.sources == [CHUNK]
        assert response.diagnostics["generator"] == model.model
        assert len(requests) == 1
        path, body = requests[0]
        assert path == "/v1/chat/completions" and body["model"] == model.model
        assert body["response_format"]["type"] == "json_schema"
        assert CHUNK.text in body["messages"][1]["content"]

        for name, group in (("baseline-groq", "GROQ"), ("baseline-cloudru", "CLOUDRU")):
            app.selectbox[0].set_value(name)
            submit()
            assert "response" not in app.session_state
            assert any(group in warning.value for warning in app.warning)
        assert len(requests) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        st.cache_resource.clear()


def test_streamlit_all_registered_assistants(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("warhammer.__main__.CACHE", tmp_path / "llm.sqlite")
    monkeypatch.setattr("warhammer.__main__.setup_retrieval", lambda _: MockRetrieval())
    monkeypatch.setattr("warhammer.llm.Model.credentials", lambda _: "fixture")
    monkeypatch.setattr("warhammer.llm.LLM.complete", MockLLM().complete)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    for name, spec in REGISTRY.items():
        app.selectbox[0].set_value(name)
        app.text_area[0].input(FACT.question)
        next(b for b in app.button if b.label == "Получить ответ").click().run()
        assert not app.exception
        response = app.session_state["response"]
        assert response.assistant_id == name and bool(response.sources) == bool(spec.search)


def test_controlled_retrieval_ablations():
    cfg = settings().retrieval
    llm = MockLLM()
    one = asyncio.run(Assistant("multihop", llm, MockRetrieval(), cfg.model_copy(
        update={"max_hops": 1})).answer(FACT.question))
    assert len(one.queries) == 1
    without_retry = asyncio.run(Assistant("corrective", llm, MockRetrieval(), cfg.model_copy(
        update={"corrective_retry": False})).answer(FACT.question))
    assert len(without_retry.queries) == 1 and without_retry.abstained
    assert "Verification" not in llm.schemas


def test_correction_is_distinct_from_abstention():

    correction = as_example("hallucinationqa", Draft(
        question="Почему на Фенрисе совсем нет зверей?", gold_answer="На Фенрисе живут звери.",
        label="false_premise", explanation="Цитата исправляет предпосылку.", evidence=FACT.evidence),
        {"c1": CHUNK}, {"expected_behavior": "correct"})
    assert not correction.should_abstain
    result = score(correction, Response(assistant_id="naive", question=correction.question,
                                        answer=correction.gold_answer, abstained=False))
    assert "abstention_fn" not in result


def test_human_review_uses_double_judged_answers(tmp_path):
    from warhammer.core import write_json, write_jsonl
    from warhammer.experiment import blind_reviews, human_agreement

    write_json(tmp_path / "manifest.json", {"id": "double"})
    store = Run(tmp_path / "observations.sqlite3")
    for example in ("single", "calibrated"):
        row = {"assistant_id": "naive", "dataset": "factqa", "example": example,
               "question": "Q", "gold_answer": "A", "judge": {"correctness": 1},
               "response": {"answer": "A", "context": []}}
        if example == "calibrated":
            row["alternate_judge"] = {"correctness": 0}
        store.save("double", "naive", example, row)

    reviews, lookup = blind_reviews(tmp_path, 1)
    assert len(reviews) == 1 and lookup[reviews[0]["review_id"]]["example"] == "calibrated"
    assert "alternate_correctness" not in reviews[0] and "assistant" not in reviews[0]
    reviews[0]["human_correctness"] = 1
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, reviews)
    result = human_agreement(tmp_path, labels, 1)
    assert result["agreement"] == 1 and result["alternate_agreement"] == 0
    assert result["alternate_n"] == len(result["disagreements"]) == 1


def test_full_e5_dev_workflow(monkeypatch, tmp_path):
    """Opt-in acceptance check with local corpus, real index and simulated LLMs."""
    import csv
    import os
    from streamlit.testing.v1 import AppTest
    from warhammer.__main__ import CHUNKS, setup_retrieval
    from warhammer.core import file_hash, read_jsonl
    from warhammer.e5 import retrieval_settings
    from warhammer.experiment import load_dataset_snapshot, select_examples
    from warhammer.llm import LLM

    if os.environ.get("WARHAMMER_FULL_CORPUS_TEST") != "1":
        pytest.skip("Set WARHAMMER_FULL_CORPUS_TEST=1 with the full local E5 index installed")

    monkeypatch.setenv("WARHAMMER_ENCODER", "e5")
    cfg = retrieval_settings(settings())
    _, rows = load_dataset_snapshot(ROOT / "benchmarks/reviewed-v2", file_hash(CHUNKS))
    examples = select_examples(rows, "dev", 1)
    retrieval = setup_retrieval(cfg, ROOT / "data/index-e5")
    monkeypatch.setattr("warhammer.__main__.setup_retrieval", lambda _: retrieval)
    monkeypatch.setattr(Model, "credentials", lambda self: "fixture")
    monkeypatch.setattr(LLM, "complete", MockLLM().complete)
    try:
        app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
        for name, spec in REGISTRY.items():
            app.selectbox[0].set_value(name)
            app.text_area[0].input(examples[0].question)
            next(button for button in app.button if button.label == "Получить ответ").click().run()
            assert not app.exception and not app.error
            response = app.session_state["response"]
            assert response.assistant_id == name and bool(response.context) == bool(spec.search)

        store = Run(tmp_path / "dev.sqlite3")
        info = {"id": "fixture", "judge": "primary", "assistant_ids": list(REGISTRY),
                "example_counts": {example.dataset: 1 for example in examples}, "calibration_fraction": 0}
        asyncio.run(evaluate(MockLLM(), cfg, retrieval, store, info, examples))
        summaries = report(store.rows("fixture"), info, tmp_path)
        assert len(summaries) == 35 and all(row["complete"] == 1 for row in summaries)
        assert len(list(read_jsonl(tmp_path / "observations.jsonl"))) == 35
        for filename, count in (("quality.csv", 7), ("rag-diagnostics.csv", 10), ("observations.csv", 35)):
            with (tmp_path / filename).open() as source:
                assert len(list(csv.DictReader(source))) == count
    finally:
        retrieval.close()


def test_partial_judgment_and_attempt_cost_survive_retries(tmp_path):
    from warhammer.llm import models

    class WithFailures(MockLLM):
        def __init__(self):
            super().__init__()
            self.aliases = models()
            self.failures = ["groq", "groq120"]

        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            if self.failures and alias == self.failures[0]:
                self.failures.pop(0)
                usage.calls += 1
                usage.input_tokens += 7
                raise RetryLater("quota")
            return await super().complete(alias, system, payload, usage, schema, **kwargs)

    cfg = settings()
    llm = WithFailures()
    run = {"id": "cost-audit", "judge": "primary", "assistant_ids": ["baseline-groq"],
           "example_counts": {"factqa": 1}, "calibration_fraction": 1}
    store = Run(tmp_path / "audit.sqlite")

    def resume():
        asyncio.run(evaluate(llm, cfg, None, store, run, [FACT]))
        summary, = report(store.rows(run["id"]), run, tmp_path)
        return summary

    failed_answer = resume()
    assert failed_answer["calls"] == 1 and failed_answer["input_tokens"] == 7
    partial = resume()
    assert (partial["complete"], partial["answered"], partial["judged"], partial["calibration_n"]) == (0, 1, 1, 0)
    assert partial["accuracy"] == partial["em"] == 1
    assert partial["calls"] == partial["judge_calls"] == 2
    assert partial["judge_input_tokens"] == 7
    complete = resume()
    assert complete["complete"] == complete["calibration_n"] == 1
    assert complete["calls"] == 2 and complete["judge_calls"] == 3
    assert resume() == complete


def test_full_matrix_exports_and_resumes_using_synthetic_dev_ids(tmp_path):
    import csv
    from warhammer.core import read_jsonl, write_json
    from warhammer.datasets import Example, KINDS
    from warhammer.experiment import blind_reviews
    from warhammer.llm import models

    examples = []
    for kind in KINDS:
        template = next(read_jsonl(ROOT / f"benchmarks/reviewed-v2/{kind}/dev.jsonl", Example))
        examples.extend(template.model_copy(update={"id": f"synthetic-{kind}-{i}"}) for i in range(10))
    info = {"id": "synthetic", "judge": "primary", "assistant_ids": list(REGISTRY),
            "example_counts": {kind: 10 for kind in KINDS}, "calibration_fraction": .2}
    write_json(tmp_path / "manifest.json", info)
    llm = MockLLM()
    llm.aliases = models()
    store = Run(tmp_path / "observations.sqlite3")
    asyncio.run(evaluate(llm, settings(), MockRetrieval(), store, info, examples))
    calls = len(llm.schemas)
    asyncio.run(evaluate(llm, settings(), MockRetrieval(), store, info, examples))
    assert len(llm.schemas) == calls
    rows = store.rows(info["id"])
    summaries = report(rows, info, tmp_path)
    assert len({(r["assistant_id"], r["example"]) for r in rows}) == 350
    assert len(summaries) == 35 and all(r["complete"] == r["judged"] == 10 and r["calibration_n"] == 2 for r in summaries)
    for filename, count in (("observations.csv", 350), ("quality.csv", 7), ("rag-diagnostics.csv", 10)):
        with (tmp_path / filename).open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    blind, lookup = blind_reviews(tmp_path, 2)
    assert len(blind) == len(lookup) == 70
    assert all(row["human_correctness"] is None and "assistant" not in row for row in blind)


def test_default_search_explains_how_to_use_the_released_index(monkeypatch, tmp_path, request):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    # This scenario starts with a cold process, after other AppTests may have cached a retriever.
    st.cache_resource.clear()
    request.addfinalizer(st.cache_resource.clear)
    monkeypatch.setenv("WARHAMMER_ENCODER", "frida")
    monkeypatch.setattr("warhammer.__main__.DATA", tmp_path)

    def incomplete(config):
        raise ValueError("Индекс ещё не завершён")

    monkeypatch.setattr("warhammer.__main__.setup_retrieval", incomplete)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    app.text_area[0].input("Как называется планета?")
    next(b for b in app.button if b.label == "Найти источники без LLM").click().run()
    assert not app.exception
    assert any("Индекс ещё не завершён" in error.value for error in app.error)
    assert any("WARHAMMER_ENCODER=e5" in caption.value for caption in app.caption)


def test_generated_candidates_preserve_expected_behavior_after_resume(tmp_path):
    from warhammer.core import read_jsonl, write_jsonl
    from warhammer.datasets import KINDS, Review, generate
    from warhammer.llm import models

    class FixtureGenerator:
        aliases = models()
        calls = 0

        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            self.calls += 1
            usage.calls += 1
            if schema is Review:
                return Review(accepted=True, unambiguous=True, evidence_correct=True, dataset_fit=True,
                              needs_multiple_sources=True, reason="fixture")
            kind = payload["dataset"]
            evidence = [Evidence(chunk_id=item["chunk_id"], quote=item["text"][:25]) for item in payload["sources"]]
            questions = {"factqa": "В каком мире есть отмеченная в источнике база?",
                         "retrievalqa": "Откуда взяты сведения о родном мире?",
                         "numericqa": "Сколько миров перечисляет источник?",
                         "hallucinationqa": "Когда база переехала в другую галактику?",
                         "multihopqa": "Какие названия связаны двумя свидетельствами?"}
            return Draft(question=questions[kind], gold_answer="fixture", evidence=evidence,
                         gold_number=2 if kind == "numericqa" else None,
                         label="false_premise" if kind == "hallucinationqa" else "answerable",
                         explanation="Первая предпосылка противоречит источнику.",
                         reasoning_steps=["Определить мир", "Прочитать название базы"], gold_points=["Мир", "База"])

    chunks = tmp_path / "chunks.jsonl"
    text = "Источник содержит сведения о расположении базы в этом мире. " * 3
    write_jsonl(chunks, [CHUNK.model_copy(update={"doc_id": str(i), "chunk_id": str(i), "text": text,
                                                 "char_end": len(text)}) for i in (1, 2)])
    llm = FixtureGenerator()
    out = tmp_path / "generated"
    for _ in range(2):
        asyncio.run(generate(llm, chunks, out, settings().benchmark, 1, "synthetic"))
    assert llm.calls == 2 * len(KINDS)
    rows = list(read_jsonl(out / "generation.jsonl"))
    assert len(rows) == len(KINDS) and all(row["accepted"] for row in rows)
    question = next(row["example"] for row in rows if row["dataset"] == "hallucinationqa")
    assert question["provenance"]["expected_behavior"] == "correct" and not question["should_abstain"]
