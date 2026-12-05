import asyncio
import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

from benchmarks.local_dev_pilot import COMPARISONS, PILOT, design
from warhammer.core import ROOT, Answer
from warhammer.experiment import load_dataset_snapshot
from warhammer.llm import Cache, LLM, Model, Usage
from warhammer.protocol import check_final_dataset


def test_review_covers_both_versions_and_keeps_dev_intact():
    old = ROOT / "benchmarks/candidate-v2"
    new = ROOT / "benchmarks/reviewed-v2"
    review = json.loads((ROOT / "results/test-review-v2.json").read_text())
    for folder, version_key, id_key in ((old, "old_version", "original_id"), (new, "reviewed_version", "reviewed_id")):
        corpus = json.loads((folder / "manifest.json").read_text())["corpus_sha256"]
        meta, rows = load_dataset_snapshot(folder, corpus)
        check_final_dataset(rows)
        assert review[version_key] == meta["version"]
        assert len(review["items"]) == 50
        assert {r[id_key] for r in review["items"]} == {x.id for x in rows if x.split == "test"}
    for path in old.glob("*/dev.jsonl"):
        assert path.read_bytes() == (new / path.relative_to(old)).read_bytes()
    shortcut = json.loads((ROOT / "results/reviewed-v2-shortcuts.json").read_text())
    assert shortcut["reviewed_version"] == review["reviewed_version"]
    assert {s["id"] for name, s in shortcut["scans"].items() if not name.endswith("-original")} == {
        x.id for x in rows if x.dataset == "multihopqa" and x.split == "test"}
    assert any(d["title"] == "Гвардия Ворона" for d in shortcut["scans"]["a6ecce-original"]["candidates"])


def test_pilot_design_is_paired_and_dev_only():
    folder = ROOT / "benchmarks/reviewed-v2"
    corpus = json.loads((folder / "manifest.json").read_text())["corpus_sha256"]
    _, rows = load_dataset_snapshot(folder, corpus)
    jobs = design(rows)
    assert len(jobs) == 96 and all(x.split == "dev" for x in jobs.values())
    for name in PILOT:
        assert len({x.dataset for (config, _), x in jobs.items() if config == name}) == 5
    for kind, names in COMPARISONS.items():
        assert Counter(config for (config, _), x in jobs.items() if x.dataset == kind and config in names) == {
            name: 5 for name in names}


def test_local_no_context_grammar_disallows_citations(tmp_path):
    spec = Model("http://127.0.0.1/v1", "test", None, None, True, json_schema=True)
    llm = LLM(Cache(tmp_path / "state.sqlite"), {"local": spec})
    choice = SimpleNamespace(message=SimpleNamespace(content='{"answer":"A","abstained":false,"citations":[]}'),
                             finish_reason="stop")
    raw = SimpleNamespace(headers={}, parse=lambda: SimpleNamespace(usage=None, choices=[choice]))
    create = AsyncMock(return_value=raw)
    llm.clients["local"] = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    asyncio.run(llm.complete("local", "Answer", {}, Usage(), Answer, citation_count=0))
    schema = create.call_args.kwargs["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["citations"]["maxItems"] == 0 and "citations" in schema["required"]
