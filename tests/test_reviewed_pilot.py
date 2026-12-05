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
    baseline = design(rows, baseline_only=True)
    assert len(baseline) == 5 and set(baseline) == {key for key in jobs if key[0] == "baseline"}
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


def test_paired_summary_keeps_errors_in_coverage_and_cost():
    from benchmarks.summarize_dev_pilot import summarize

    experiment = {"manifest": {"design": {"retrievalqa": ["a", "b"]}, "baseline_only": True},
                  "rows": [{"id": "a", "config": "baseline", "dataset": "retrievalqa", "status": "invalid_output",
                            "seconds": 2, "calls": [{"calls": 2, "input_tokens": 100, "output_tokens": 12}]}]}
    summary, = summarize(experiment)
    assert (summary["expected"], summary["ok"], summary["errors"], summary["requests"]) == (1, 0, 1, 2)
    assert summary["em"] is None and summary["em_n"] == 0 and summary["input_tokens"] == 100


def test_streamlit_local_comparison_matches_saved_run():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    selector = next(item for item in app.radio if item.label == "Сравнение конфигураций")
    selector.set_value("RetrievalQA").run()
    assert not app.exception
    table, = [item.value for item in app.dataframe if "Конфигурация" in item.value.columns]
    hybrid = table.loc[table["Конфигурация"] == "hybrid"].iloc[0]
    assert (len(table), hybrid["Попыток"], hybrid["Верных ответов"], hybrid["Ошибок формата"]) == (5, 5, 5, 0)
    paired = next(item for item in app.selectbox if item.label == "Конфигурация dev-прогона")
    paired.set_value("corrective").run()
    answers, = [item.value for item in app.dataframe if "После" in item.value.columns]
    assert len(answers) == 5 and "Ваал Секундус" in set(answers["После"])


def test_checked_in_dev_results_cover_the_declared_design():
    from warhammer.core import fingerprint
    from benchmarks.summarize_dev_pilot import summarize
    import csv

    store = ROOT / "results"
    reviews = json.loads((store / "reviewed-v2-dev-answer-review.json").read_text())["rows"]
    ratings = {(r["model"], r["config"], r["id"]): r["correct"] for r in reviews if r["status"] == "ok"}
    assert len(reviews) == 101 and sum(row["common_five"] for row in reviews) == 35
    actual = []
    all_keys = set()
    for name in ("local", "small"):
        run = json.loads((store / f"reviewed-v2-dev-{name}.json").read_text())
        manifest = run["manifest"]
        assert run["run_id"] == fingerprint(manifest) and manifest["split"] == "dev"
        _, examples = load_dataset_snapshot(ROOT / "benchmarks/reviewed-v2", manifest["corpus_sha256"])
        jobs = design(examples, baseline_only=manifest.get("baseline_only", False))
        assert len(run["rows"]) == run["expected"] == len(jobs)
        assert {(r["config"], r["id"]) for r in run["rows"]} == set(jobs)
        all_keys.update((manifest["model"]["model"], *key) for key in jobs)
        actual.extend(summarize(run, ratings))
    assert {(r["model"], r["config"], r["id"]) for r in reviews} == all_keys
    with (store / "reviewed-v2-dev-comparison.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert [{k: "" if v is None else str(v) for k, v in r.items()} for r in actual] == saved


def test_agentic_comparison_reproduces_from_identical_dev_questions():
    from benchmarks.compare_agentic_dev import compare
    from warhammer.core import file_hash

    store = ROOT / "results"
    before = json.loads((store / "reviewed-v2-dev-local.json").read_text())
    after = json.loads((store / "reviewed-v2-agentic-dev.json").read_text())
    saved = json.loads((store / "reviewed-v2-agentic-comparison.json").read_text())
    assert saved == compare(before, after)
    assert after["manifest"]["dev_file_sha256"] == {
        kind: file_hash(ROOT / "benchmarks/reviewed-v2" / kind / "dev.jsonl")
        for kind in ("multihopqa", "hallucinationqa")
    }


def test_saved_frida_ranks_and_metrics_use_frozen_hybrid_dev_pools():
    from statistics import mean
    from warhammer.core import file_hash
    from warhammer.metrics import retrieval_metrics

    source = ROOT / "results/full-index-e5-dev.json"
    first = json.loads(source.read_text())
    second = json.loads((ROOT / "results/frida-candidates-dev.json").read_text())
    assert second["source_sha256"] == file_hash(source)
    assert first["dev_sha256"] == second["dev_sha256"] == file_hash(ROOT / "benchmarks/reviewed-v2/retrievalqa/dev.jsonl")
    baseline = {r["query_id"]: r for r in first["observations"] if r["retriever"] == "hybrid"}
    assert len(baseline) == second["questions"] == 5
    for depth in (5, 10, 15):
        for method in ("hybrid", "hybrid_then_frida"):
            group = second["groups"][f"{method}@{depth}"]
            assert len(group["rows"]) == len(baseline)
            assert {r["id"] for r in group["rows"]} == baseline.keys()
            for row in group["rows"]:
                question = baseline[row["id"]]
                documents = {p["chunk_id"]: p["doc_id"] for p in question["top_results"][:depth]}
                assert len(documents) == len(row["ranked"]) == depth
                assert set(row["ranked"]) == documents.keys()
                if method == "hybrid":
                    assert row["ranked"] == list(documents)
                for level, ids in (("chunk", row["ranked"]), ("doc", [documents[k] for k in row["ranked"]])):
                    scores = retrieval_metrics(ids, question[f"gold_{level}_ids"], ks=(1, 3, 5))
                    assert all(row["metrics"][f"{level}_{k}"] == v for k, v in scores.items())
            assert group["summary"] == {k: mean(r["metrics"][k] for r in group["rows"]) for k in group["summary"]}


def test_new_dev_runs_have_matched_inputs_and_isolated_evidence():
    from warhammer.core import file_hash, fingerprint, read_jsonl

    benchmark = ROOT / "benchmarks"
    cross = benchmark / "dev-cross-article/dev.jsonl"
    units = benchmark / "dev-numeric-units.jsonl"
    by_id = {e["id"]: e for e in read_jsonl(cross)}
    cases = [
        ("dev-fact-numeric-full", {kind: (benchmark / "reviewed-v2" / kind / "dev.jsonl",
                                          ["baseline", "hybrid"]) for kind in ("factqa", "numericqa")}),
        ("dev-cross-article-pilot", {"multihopqa": (cross, ["single-article", "hybrid", "hops1", "hops2",
                                                             "hops3", "hops3-small"])}),
        ("dev-evidence-controls", {"numericqa": (units, ["hybrid"]),
                                   "multihopqa": (cross, ["gold-first", "gold-second", "gold-pair"])})
    ]
    for name, files in cases:
        run = json.loads((ROOT / "results" / f"{name}.json").read_text())
        manifest = run["manifest"]
        assert run["run_id"] == fingerprint(manifest)
        assert manifest["dev_file_sha256"] == {k: file_hash(path) for k, (path, _) in files.items()}
        expected = {(config, e["id"]) for path, configs in files.values() for e in read_jsonl(path)
                    for config in configs if e["split"] == "dev"}
        assert len(expected) == run["expected"] == len(run["rows"])
        assert {(r["config"], r["id"]) for r in run["rows"]} == expected
        for row in run["rows"]:
            if row["status"] != "ok":
                continue
            if row["config"] == "single-article":
                assert len({s["doc_id"] for s in row["context_spans"]}) == 1
            if row["config"].startswith("gold-"):
                gold = [e["chunk_id"] for e in by_id[row["id"]]["evidence"]]
                allowed = {"gold-first": gold[:1], "gold-second": gold[1:], "gold-pair": gold}
                assert row["context_ids"] == allowed[row["config"]]
