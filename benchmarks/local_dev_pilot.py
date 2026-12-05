"""Run the predeclared dev comparisons against a loopback llama.cpp server."""
import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

from filelock import FileLock

from warhammer.__main__ import CHUNKS, setup_retrieval
from warhammer.assistants import Assistant
from warhammer.core import ROOT, file_hash, fingerprint, read_jsonl, settings, write_json
from warhammer.datasets import Example, KINDS
from warhammer.e5 import retrieval_settings
from warhammer.experiment import load_dataset_snapshot, select_examples
from warhammer.llm import Cache, LLM, LLMError, Model
from warhammer.metrics import score

MODELS = {
    "qwen2.5-1.5b-instruct-q4_k_m": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "qwen2.5-0.5b-instruct-q4_k_m": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
}
CONFIGS = {
    "baseline": ("baseline-ollama", {}), "naive": ("naive", {}), "hybrid": ("hybrid", {}),
    "rerank15": ("reranking", {}), "hops3": ("multihop", {}), "corrective": ("corrective", {}),
    "rerank5": ("reranking", {"rerank_candidates": 5}), "rerank10": ("reranking", {"rerank_candidates": 10}),
    "hops1": ("multihop", {"max_hops": 1}), "hops2": ("multihop", {"max_hops": 2}),
    "hops3-small": ("multihop", {"context_chars": 3000}),
    "corrective-no-retry": ("corrective", {"corrective_retry": False}),
}
PILOT = ("baseline", "naive", "hybrid", "rerank15", "hops3", "corrective")
COMPARISONS = {
    "retrievalqa": ("naive", "hybrid", "rerank5", "rerank10", "rerank15"),
    "multihopqa": ("naive", "hybrid", "hops1", "hops2", "hops3", "hops3-small"),
    "hallucinationqa": ("naive", "hybrid", "corrective", "corrective-no-retry"),
}


def design(examples, *, baseline_only=False):
    jobs = {}
    for item in select_examples(examples, "dev", 1):
        for name in (("baseline",) if baseline_only else PILOT):
            jobs[name, item.id] = item
    if baseline_only:
        return jobs
    for kind, names in COMPARISONS.items():
        for item in select_examples(examples, "dev", None, (kind,)):
            for name in names:
                jobs[name, item.id] = item
    return jobs


class MeasuredLLM(LLM):
    async def complete(self, alias, system, payload, usage, schema=None, **kwargs):
        before = asdict(usage)
        try:
            return await super().complete(alias, system, payload, usage, schema, force=True, **kwargs)
        finally:
            self.trace.append({"schema": schema.__name__ if schema else "text",
                               **{key: count - before[key] for key, count in asdict(usage).items()}})


async def pilot(args):
    cfg = retrieval_settings(settings())
    if args.agentic_dev:
        metadata = json.loads((args.dataset / "manifest.json").read_text())
        if metadata["corpus_sha256"] != file_hash(CHUNKS):
            raise ValueError("Dataset and local corpus differ")
        examples = []
        files = {}
        for kind in ("multihopqa", "hallucinationqa"):
            path = args.dataset / kind / "dev.jsonl"
            partition = list(read_jsonl(path, Example))
            if len(partition) != 5 or any(e.dataset != kind or e.split != "dev" for e in partition):
                raise ValueError(f"Expected five dev questions in {path}")
            examples.extend(partition)
            files[kind] = file_hash(path)
        configs = ("hops3", "corrective", "corrective-no-retry", "hops1", "hops2", "hops3-small")
        jobs = {(name, e.id): e for name in configs for e in examples if name in COMPARISONS[e.dataset]}
    else:
        metadata, examples = load_dataset_snapshot(args.dataset, file_hash(CHUNKS))
        jobs = design(examples, baseline_only=args.baseline_only)
    endpoint = f"http://127.0.0.1:{args.port}/v1"
    with urlopen(f"http://127.0.0.1:{args.port}/props", timeout=10) as reply:
        server = json.load(reply)
    if server["model_alias"] != args.model or not Path(server["model_path"]).samefile(args.weights):
        raise ValueError("The server must load the specified model file and alias")
    if not server["build_info"].startswith(args.server_build + "-"):
        raise ValueError("The running llama.cpp build differs from the requested build")
    model = Model(endpoint, args.model, None, None, True, json_schema=True)
    inputs = sorted([*ROOT.glob("warhammer/*.py"), *ROOT.glob("prompts/*.txt"), Path(__file__).resolve()])
    manifest = {
        "dataset_version": metadata["version"], "split": "dev", "corpus_sha256": metadata["corpus_sha256"],
        "model": model.identity(), "weights_sha256": file_hash(args.weights),
        "server_build": server["build_info"], "context_tokens": server["default_generation_settings"]["n_ctx"],
        "slots": server["total_slots"], "seed": server["default_generation_settings"]["params"]["seed"], "temperature": 0, "judge": None,
        "index": None if args.baseline_only else json.loads((args.index / "checkpoint.json").read_text()),
        "embedding": None if args.baseline_only else cfg.embedding.model_dump(),
        "baseline_only": args.baseline_only,
        "retrieval_defaults": cfg.retrieval.model_dump(), "overrides": CONFIGS, "prompt_response_cache": False,
        "assets": {str(path.relative_to(ROOT)): file_hash(path) for path in inputs},
        "design": {kind: [e.id for e in select_examples(examples, "dev", None, (kind,))] for kind in KINDS if any(e.dataset == kind for e in examples)},
    }
    if args.agentic_dev:
        manifest.update(dev_file_sha256=files, comparisons="agentic-dev")
    if manifest["weights_sha256"] != MODELS[args.model]:
        raise ValueError("Unexpected local model checksum")
    run_id = fingerprint(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out) + ".lock", timeout=0):
        result = json.loads(args.out.read_text()) if args.out.exists() else {
            "run_id": run_id, "manifest": manifest, "expected": len(jobs), "rows": []}
        if result["run_id"] != run_id:
            raise ValueError("Use a separate output file for this model, code or configuration")
        done = {(r["config"], r["id"]) for r in result["rows"]}
        async with MeasuredLLM(Cache(ROOT / ".cache/local-dev-llm.sqlite"), {"local": model}, retries=1) as llm:
            await llm.inspect_model("local")
            retrieval = None if args.baseline_only else setup_retrieval(cfg, args.index)
            try:
                for (name, identity), item in jobs.items():
                    if (name, identity) in done:
                        continue
                    mode, changes = CONFIGS[name]
                    assistant = Assistant(mode, llm, retrieval, cfg.retrieval.model_copy(update=changes), model="local")
                    row = {"id": identity, "config": name, "dataset": item.dataset}
                    llm.trace = []
                    start = time.monotonic()
                    try:
                        response = await assistant.answer(item.question)
                        row.update(status="ok", answer=response.answer, abstained=response.abstained,
                                   queries=response.queries, diagnostics=response.diagnostics,
                                   context_ids=[h.chunk.chunk_id for h in response.context],
                                   cited_ids=[c.chunk_id for c in response.sources],
                                   metrics=score(item, response, has_retrieval=mode != "baseline-ollama"))
                    except LLMError as error:
                        row.update(status=error.category, message=str(error))
                    row.update(seconds=time.monotonic() - start, calls=llm.trace)
                    result["rows"].append(row)
                    write_json(args.out, result)
                    print(f"{len(result['rows'])}/{len(jobs)} {name} {item.dataset} {row['status']}", flush=True)
            finally:
                if retrieval is not None:
                    retrieval.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmarks/reviewed-v2")
    parser.add_argument("--index", type=Path, default=ROOT / "data/index-e5")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--model", choices=list(MODELS), default="qwen2.5-1.5b-instruct-q4_k_m")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--agentic-dev", action="store_true", help="Repeat the multi-hop and corrective ablations on dev only")
    scope.add_argument("--baseline-only", action="store_true", help="Run one question of each dev kind without retrieval")
    parser.add_argument("--server-build", required=True)
    parser.add_argument("--out", required=True, type=Path)
    asyncio.run(pilot(parser.parse_args()))
