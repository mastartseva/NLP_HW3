import asyncio

from warhammer.assistants import Assistant, ContextCheck, EvidenceChoice, Verification
from warhammer.core import Answer, Chunk, Hit, settings
from warhammer.evidence import ArticleEvidence, retry_query, words


def hit(title, text):
    return Hit(chunk=Chunk(doc_id=title, chunk_id=title, title=title, position=0, text=text,
                           char_start=100, char_end=100 + len(text)))


class Search:
    def __init__(self, first, second):
        self.first, self.second, self.queries = first, second, []
        self.evidence = ArticleEvidence([r.chunk for r in first + second])

    def hybrid(self, query, k):
        self.queries.append(query)
        return self.first if len(self.queries) == 1 else self.second


def test_linked_subquestion_carries_only_source_backed_spans():
    source = hit("Маяк Искра", "Экспедиция обнаружила, что Маяк Искра работает на планете Элида.")
    second = hit("Элида", "В древности этот мир назывался Лигос. История продолжается.")
    search = Search([source], [second])

    class Reader:
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            if schema is EvidenceChoice:
                options = payload["options"]
                picked = next(o["id"] for o in options if o.get("entity") == "Элида" or "Лигос" in o["quote"])
                return schema(evidence_id=picked)
            assert [e["title"] for e in payload["context"]] == ["Маяк Искра", "Элида"]
            return Answer(answer="Лигос", abstained=False, citations=[1, 2])

    result = asyncio.run(Assistant("multihop", Reader(), search, settings().retrieval).answer(
        "Как назывался в древности мир, где работает Маяк Искра?"))
    assert search.queries == result.queries and len(search.queries) == 2 and "Элида" in search.queries[1]
    assert result.answer == "Лигос" and result.diagnostics["hops"][0]["bridge"] in source.chunk.text
    for view, full in zip(result.context, [source, second], strict=True):
        assert view.chunk.text == full.chunk.text[view.chunk.char_start - 100:view.chunk.char_end - 100]


def test_repeated_rewrite_rechecks_new_evidence_and_can_answer():
    question = "Как называется столица Тирона?"
    first = hit("Отчёт", "Экспедиция посетила дальний берег.")
    second = hit("Архив", "Столица Тирона называется Арка.")
    search = Search([first], [second])

    class Reader:
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            if schema is ContextCheck:
                proof = next((r["id"] for r in payload["context"] if "Арка" in r["text"]), 0)
                return schema(sufficient=bool(proof), evidence_id=proof, reason="Проверено", next_query=question)
            answer = Answer(answer="Арка", abstained=False, citations=[1])
            return Verification(supported=True, revised=answer) if schema is Verification else answer

    result = asyncio.run(Assistant("corrective", Reader(), search, settings().retrieval).answer(question))
    assert result.answer == "Арка" and [r["accepted"] for r in result.diagnostics["checks"]] == [False, True]
    assert len(search.queries) == 2 and set(words(search.queries[1])) != set(words(question))
    assert result.sources[0].chunk_id == second.chunk.chunk_id


def test_unsupported_positive_cannot_override_missing_subject():
    class Reader:
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            assert schema is ContextCheck
            return schema(sufficient=True, evidence_id=1, next_query=payload["question"], reason="по теме")

    unrelated = hit("Летопись", "Древняя столица королевства стояла у реки.")
    search = Search([unrelated], [unrelated])
    result = asyncio.run(Assistant("corrective", Reader(), search, settings().retrieval).answer(
        "Как называлась столица королевства «Эридан»?"))
    assert result.abstained and result.sources == [] and len(search.queries) == 2
    assert not any(r["accepted"] for r in result.diagnostics["checks"])
    assert retry_query("Эридан?", "эРИДАН!") != "Эридан?"


def test_retried_affiliation_is_corrected_from_a_cited_role():
    first = hit("Архив", "Поход начался ранней весной.")
    proof = hit("Реестр", "Элин, хранитель Южной Башни")
    search = Search([first], [proof])

    class Reader:
        async def complete(self, alias, system, payload, usage, schema, **kwargs):
            assert schema is ContextCheck
            return schema(sufficient=False, reason="Нет связи", next_query="", evidence_id=0)

    result = asyncio.run(Assistant("corrective", Reader(), search, settings().retrieval).answer(
        "Как Элин стал хранителем Северной Башни?"))
    assert result.diagnostics["stop"] == "corrected_premise" and len(search.queries) == 2
    assert result.abstained and proof.chunk.text in result.answer
    assert [s.chunk_id for s in result.sources] == ["Реестр"]


def test_rewrite_preserves_short_compound_name_and_rejects_a_topic_only_list():
    from warhammer.evidence import supports_requested_list

    question = "Как звали каждого из жителей Т'ан?"
    assert "Т'ан" in retry_query(question, "Когда прибыла экспедиция?")
    assert not supports_requested_list(question, "Т'ан обнаружила исследовательская группа.")
    assert supports_requested_list(question, "Оба жителя названы в реестре: Орен и Мая.")


def test_name_extraction_is_unambiguous_and_specific_to_the_language_requested():
    from warhammer.evidence import named_answer

    question = "Как называется столица мира?"
    assert named_answer(question, "Столица известна как **Арка**.") == "Арка"
    assert not named_answer(question, "Раньше она известна как **Арка**. Теперь она известна как **Мира**.")
    assert not named_answer("Кто основал столицу?", "Столица известна как **Арка**.")
    assert named_answer("Какое английское название носит город?", "**Арка** (англ. **The Arch**)") == "The Arch"


def test_evidence_lookup_finds_named_attribution_beyond_retrieved_articles():
    from warhammer.evidence import AFFILIATION, attributed_role

    hidden = hit("Альманах", "Дара, хранитель Южной Башни")
    catalog = ArticleEvidence([hidden.chunk])
    claim = AFFILIATION.search("Дара была хранителем Северной Башни")
    candidates = list(catalog.attributed_passages(claim["subject"]))
    assert [attributed_role(claim, p) for p in candidates] == [hidden.chunk.text]
    assert candidates[0].hit.chunk.chunk_id == hidden.chunk.chunk_id
