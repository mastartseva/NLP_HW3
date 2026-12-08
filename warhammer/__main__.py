import argparse
import asyncio
import json
import logging
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import yaml
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field

from .assistants import OPTIONAL, REGISTRY, Assistant
from .core import DATA, ROOT, Chunk, file_hash, read_jsonl, settings, write_json, write_jsonl
from .corpus import chunk_corpus, corpus_pdf, prepare
from .datasets import KINDS, deduplicate, generate, verify_against_corpus
from .experiment import (
    Run, blind_reviews, check_split_access, evaluate, human_agreement, load_dataset_snapshot, manifest, report, select_examples,
)
from .llm import Cache, LLM, LLMError, Usage, prompt
from .e5 import encoder_profile, retrieval_settings
from .retrieval import Retrieval, build_index, create_embedder, tokenizer_for
from .protocol import check_final_dataset
from .search_eval import run_search_eval

PROCESSED = DATA / "processed"
CHUNKS = PROCESSED / "chunks.jsonl"
INDEX = DATA / ("index-e5" if encoder_profile() == "e5" else "index")
CACHE = DATA / "cache/llm.sqlite3"
BENCHMARKS = DATA / "benchmark"
PILOT = ROOT / "benchmarks/pilot"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Требуется положительное число")
    return number


def fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Требуется число от 0 до 1")
    return number


def arguments():
    parser = argparse.ArgumentParser(description="Warhammer RAG Benchmark")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("prepare", help="Загрузка и очистка корпуса")
    clean.add_argument("--parquet", type=Path)
    commands.add_parser("chunk", help="Разбиение корпуса токенизатором FRIDA")
    pdf = commands.add_parser("pdf", help="Сборка PDF-доказательства")
    pdf.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/Supplemental/Arial.ttf"))
    index = commands.add_parser("index", help="Продолжить или собрать индекс Qdrant")
    index.add_argument("--path", type=Path, default=INDEX)
    index.add_argument("--limit", type=positive, help="Максимум чанков в указанном индексе")
    verify = commands.add_parser("verify-index", help="Сверить все точки Qdrant с корпусом")
    verify.add_argument("--index", type=Path, default=INDEX)
    verify.add_argument("--out", type=Path)
    api = commands.add_parser("smoke-api", help="Проверить модель и один структурированный ответ")
    api.add_argument("provider", choices=["groq", "groq120", "cloudru", "openrouter20", "openrouter120", "ollama"])
    qa = commands.add_parser("ask", help="Запросить ответ ассистента")
    qa.add_argument("assistant", choices=list(REGISTRY | OPTIONAL))
    qa.add_argument("question")
    qa.add_argument("--index", type=Path, default=INDEX)
    qa.add_argument("--allow-partial-index", action="store_true")
    gen = commands.add_parser("generate", help="Сгенерировать кандидаты пяти типов")
    gen.add_argument("--per-kind", type=positive, default=5)
    gen.add_argument("--skip-semantic-dedup", action="store_true", help="Только точная и символьная дедупликация")
    gen.add_argument("--out", type=Path, default=BENCHMARKS / "generated")
    check = commands.add_parser("verify-data", help="Проверить цитаты и разбиение")
    check.add_argument("--dataset", type=Path, default=PILOT)
    check.add_argument("--final", action="store_true", help="Проверить требования независимого test")
    search = commands.add_parser("search-eval", help="RetrievalQA без облачных запросов")
    search.add_argument("--dataset", type=Path, default=PILOT)
    search.add_argument("--split", choices=["dev", "test"], default="dev")
    search.add_argument("--per-kind", type=positive)
    search.add_argument("--index", type=Path, default=INDEX)
    search.add_argument("--bm25-only", action="store_true")
    search.add_argument("--out", type=Path, default=DATA / "results/retrieval-only.json")
    run = commands.add_parser("benchmark", help="Оценить ассистентов и записать отчёт")
    run.add_argument("--final", action="store_true", help="Проверить и оценить все 350 ячеек итоговой матрицы")
    run.add_argument("--dataset", type=Path, default=PILOT)
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument("--assistants", nargs="+", choices=list(REGISTRY | OPTIONAL),
                     default=None)
    run.add_argument("--kind", action="append", choices=KINDS, help="Оценить только указанный тип вопросов")
    run.add_argument("--per-kind", type=positive)
    run.add_argument("--index", type=Path, default=INDEX)
    run.add_argument("--judge", choices=["primary", "none"], default="primary")
    run.add_argument("--calibration", type=fraction, help="Доля ответов для второго судьи (0.2 для --final, иначе 0)")
    run.add_argument("--out", type=Path, default=DATA / "results")
    run.add_argument("--resume-run", help="Продолжить существующий прогон после изменений в коде, сохранив его ID")
    review = commands.add_parser("human-review", help="Экспорт слепой разметки или отчёт о согласии")
    review.add_argument("--run", required=True, type=Path)
    review.add_argument("--per-group", type=positive, default=2)
    review.add_argument("--labels", type=Path, help="Заполненный JSONL только для импорта оценок")
    review.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


class Smoke(BaseModel):
    status: str = Field(min_length=1, max_length=100)


def setup_retrieval(cfg, path=INDEX, allow_partial=False):
    if not (path / "checkpoint.json").is_file():
        raise FileNotFoundError("Индекс отсутствует. Для сборки выполните python -m warhammer index.")
    return Retrieval(path, CHUNKS, cfg.embedding, cfg.retrieval, allow_partial=allow_partial)


async def api_smoke(alias):
    usage = Usage()
    async with LLM(Cache(CACHE), namespace="smoke", retries=0) as llm:
        model = await llm.inspect_model(alias)
        response = await llm.complete(alias, prompt("smoke"), {"instruction": "Укажи status=ok"}, usage,
                                      Smoke, max_tokens=256, force=True)
        if response.status.casefold() != "ok":
            raise LLMError("Ответ прошёл JSON-схему, но отличается от контрольного значения")
        show({"model": model, "response": response.model_dump(), "usage": vars(usage),
              "rate_headers": llm.rate_headers.get(alias, {})})


async def ask(cfg, args):
    retrieval = setup_retrieval(cfg, args.index, args.allow_partial_index) if (
        REGISTRY | OPTIONAL)[args.assistant].search else None
    try:
        async with LLM(Cache(CACHE)) as llm:
            response = await Assistant(args.assistant, llm, retrieval, cfg.retrieval).answer(args.question)
        show(response.model_dump(mode="json"))
    finally:
        if retrieval:
            retrieval.close()


async def generation(cfg, args):
    async with LLM(Cache(CACHE), namespace=f"generation/{file_hash(CHUNKS)}") as llm:
        for alias in {cfg.benchmark.generator, cfg.benchmark.validator}:
            llm.aliases[alias].credentials()
        embedder = None if args.skip_semantic_dedup else lambda: create_embedder(cfg.embedding)
        show(await generate(llm, CHUNKS, args.out, cfg.benchmark, args.per_kind,
                            file_hash(CHUNKS), load_embedder=embedder))


async def benchmark(cfg, args):
    if args.calibration is None:
        args.calibration = .2 if args.final else 0.
    if args.final and args.calibration <= 0:
        raise ValueError("Для --final укажите положительную долю второго судьи через --calibration")
    if args.assistants is None:
        args.assistants = list(REGISTRY) if args.final else ["baseline-groq", "baseline-cloudru", "naive", "hybrid", "reranking"]
    if args.final and (args.split != "test" or args.per_kind or args.kind or set(args.assistants) != set(REGISTRY)
                       or args.judge == "none"):
        raise ValueError("--final требует --split test, всех семерых ассистентов и основного судью без ограничения выборки")
    if len(set(args.assistants)) != len(args.assistants):
        raise ValueError("Список ассистентов содержит дубликаты")
    if args.calibration and args.judge == "none":
        raise ValueError("Калибровка требует основного судью")
    corpus = file_hash(CHUNKS)
    snapshot, rows = load_dataset_snapshot(args.dataset, corpus)
    check_split_access(snapshot, args.split)
    if args.final:
        check_final_dataset(rows)
        validate_evidence(rows)
        if snapshot.get("status") != "released":
            raise ValueError("Итоговый прогон доступен для утверждённого снимка со status=released")
    kinds = [kind for kind in KINDS if not args.kind or kind in args.kind]
    examples = select_examples(rows, args.split, args.per_kind, kinds)
    retrieval = None
    async with LLM(Cache(CACHE), namespace=f"benchmark/{corpus}", concurrency=4, max_retry_wait=60) as llm:
        spec = REGISTRY | OPTIONAL
        required = {spec[name].model for name in args.assistants}
        if args.judge == "primary":
            required.add(cfg.benchmark.judge)
        if args.calibration:
            required.add(cfg.benchmark.alternate_judge)
        for alias in sorted(required):
            llm.aliases[alias].credentials()
        if any(spec[name].search for name in args.assistants):
            retrieval = setup_retrieval(cfg, args.index)
        try:
            state = json.loads((args.index / "checkpoint.json").read_text()) if retrieval else None
            info = manifest(cfg, examples, args.split, corpus, state, llm, args.assistants,
                            args.judge, args.calibration, snapshot_version=snapshot["version"])
            info["example_counts"] = dict(Counter(item.dataset for item in examples))
            if args.resume_run:
                out = args.out / args.resume_run
                manifest_path = out / "manifest.json"
                if not manifest_path.is_file():
                    raise ValueError(f"Не найден манифест прогона для продолжения: {manifest_path}")
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                identity_fields = (
                    "dataset_version", "config", "split", "examples", "dataset_sha256",
                    "corpus_sha256", "index", "assistant_ids", "models", "judge",
                    "calibration_fraction", "example_counts",
                )
                mismatched = [field for field in identity_fields if previous.get(field) != info.get(field)]
                if mismatched:
                    raise ValueError("Нельзя продолжить этот прогон: изменились " + ", ".join(mismatched))
                info = previous
            else:
                out = args.out / info["id"]
            logging.info("Run %s", out)
            out.mkdir(parents=True, exist_ok=True)
            with FileLock(out / ".benchmark.lock", timeout=0):
                if not args.resume_run:
                    write_json(out / "manifest.json", info)
                llm.set_cooldown_path(out / "provider_cooldowns.json")
                store = Run(out / "observations.sqlite3")
                try:
                    await evaluate(llm, cfg, retrieval, store, info, examples)
                finally:
                    summary = report(store.rows(info["id"]), info, out)
            pending = sum(row["pending"] for row in summary)
            show({"run": info["id"], "path": str(out),
                  "complete": sum(row["complete"] for row in summary), "pending": pending,
                  "retryable_pending": sum(row["retryable_pending"] for row in summary),
                  "content_filtered": sum(row["content_filtered"] for row in summary)})
            return 3 if pending else 0
        except Timeout as exc:
            raise ValueError(f"Этот прогон уже выполняется: {exc.lock_file}") from exc
        finally:
            if retrieval:
                retrieval.close()


def validate_evidence(examples):
    chunks = {chunk.chunk_id: chunk for chunk in read_jsonl(CHUNKS, Chunk)}
    for item in examples:
        verify_against_corpus(item, chunks)


def verify_dataset(path, final=False):
    _, examples = load_dataset_snapshot(path, file_hash(CHUNKS))
    if not examples or deduplicate(examples)[1]:
        raise ValueError("Пустая выборка или повторяющиеся вопросы dev и test")
    if final:
        check_final_dataset(examples)
    validate_evidence(examples)
    counts = Counter()
    for item in examples:
        counts[f"{item.dataset}/{item.split}"] += 1
    show(counts)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = arguments()
    try:
        cfg = settings(args.config)
        if args.command in {"index", "verify-index", "ask", "generate", "search-eval", "benchmark"}:
            cfg = retrieval_settings(cfg)
        if args.command == "prepare":
            path = args.parquet or DATA / "raw/warhammer40k.parquet"
            show(prepare(cfg.corpus, PROCESSED, path if path.exists() or args.parquet else None))
        elif args.command == "chunk":
            show(chunk_corpus(PROCESSED, cfg.embedding, tokenizer_for(cfg.embedding)))
        elif args.command == "pdf":
            path = PROCESSED / "warhammer-corpus.pdf"
            pages = corpus_pdf(PROCESSED, path, args.font)
            stats_path = PROCESSED / "statistics.json"
            stats = json.loads(stats_path.read_text())
            stats.update(pdf_pages=pages, pdf_sha256=file_hash(path), pdf_format="A4")
            write_json(stats_path, stats)
            show({"path": str(path), "pages": pages})
        elif args.command == "index":
            if args.limit and args.path.resolve() == INDEX.resolve():
                raise ValueError("Для пилота --limit задайте отдельный --path")
            if not CHUNKS.exists():
                raise FileNotFoundError(CHUNKS)
            started = time.perf_counter()
            encoder = create_embedder(cfg.embedding)
            logging.info("%s device=%s", cfg.embedding.model, encoder.device)
            state = build_index(args.path, CHUNKS, cfg.embedding, encoder, limit=args.limit)
            show({**state, "device": encoder.device, "elapsed_seconds": time.perf_counter() - started,
                  "max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        elif args.command == "verify-index":
            from .index_check import verify_index

            result = verify_index(args.index, CHUNKS, cfg.embedding)
            if args.out:
                write_json(args.out, result)
            show(result)
        elif args.command == "smoke-api":
            asyncio.run(api_smoke(args.provider))
        elif args.command == "ask":
            asyncio.run(ask(cfg, args))
        elif args.command == "generate":
            asyncio.run(generation(cfg, args))
        elif args.command == "search-eval":
            retriever = None if args.bm25_only else setup_retrieval(cfg, args.index)
            try:
                result = run_search_eval(args.dataset, CHUNKS, args.split, args.per_kind,
                                         cfg.retrieval.rank_depth, retriever)
                result["embedding"] = cfg.embedding.model_dump() if retriever else None
                write_json(args.out, result)
                show(result["summary"])
            finally:
                if retriever:
                    retriever.close()
        elif args.command == "benchmark":
            return asyncio.run(benchmark(cfg, args))
        elif args.command == "human-review":
            if args.labels:
                agreement = human_agreement(args.run, args.labels, args.per_group)
                write_json(args.out, agreement)
                show(agreement)
            else:
                rows, _ = blind_reviews(args.run, args.per_group)
                if not rows:
                    raise ValueError("В этом прогоне ещё нет ответов с вердиктом")
                if args.out.exists():
                    raise ValueError("Укажите новый файл экспорта, чтобы сохранить имеющуюся разметку")
                write_jsonl(args.out, rows)
                show({"exported": len(rows), "path": str(args.out)})
        elif args.command == "verify-data":
            verify_dataset(args.dataset, args.final)
    except (LLMError, OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        logging.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logging.info("Остановлено. Сохранённые батчи и записи доступны для продолжения.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
