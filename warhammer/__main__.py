import argparse
import asyncio
import json
import logging
import resource
import sys
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from .assistants import OPTIONAL, REGISTRY, Assistant
from .core import DATA, ROOT, Chunk, file_hash, fingerprint, read_jsonl, settings, write_json, write_jsonl
from .corpus import chunk_corpus, corpus_pdf, prepare
from .datasets import KINDS, deduplicate, generate, verify_against_corpus
from .experiment import Run, blind_reviews, dataset_rows, evaluate, human_agreement, manifest, report
from .llm import Cache, LLM, LLMError, Usage, prompt
from .retrieval import Frida, Retrieval, build_index, tokenizer_for
from .search_eval import run_search_eval

PROCESSED = DATA / "processed"
CHUNKS = PROCESSED / "chunks.jsonl"
INDEX = DATA / "index"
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
    api = commands.add_parser("smoke-api", help="Проверить модель и один структурированный ответ")
    api.add_argument("provider", choices=["groq", "groq120", "cloudru", "ollama"])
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
    search = commands.add_parser("search-eval", help="RetrievalQA без облачных запросов")
    search.add_argument("--dataset", type=Path, default=PILOT)
    search.add_argument("--split", choices=["dev", "test"], default="dev")
    search.add_argument("--per-kind", type=positive)
    search.add_argument("--index", type=Path, default=INDEX)
    search.add_argument("--bm25-only", action="store_true")
    search.add_argument("--out", type=Path, default=DATA / "results/retrieval-only.json")
    run = commands.add_parser("benchmark", help="Оценить ассистентов и записать отчёт")
    run.add_argument("--dataset", type=Path, default=PILOT)
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument("--assistants", nargs="+", choices=list(REGISTRY | OPTIONAL),
                     default=["baseline-groq", "baseline-cloudru", "naive", "hybrid", "reranking"])
    run.add_argument("--kind", action="append", choices=KINDS, help="Оценить только указанный тип вопросов")
    run.add_argument("--per-kind", type=positive)
    run.add_argument("--index", type=Path, default=INDEX)
    run.add_argument("--judge", choices=["primary", "none"], default="primary")
    run.add_argument("--calibration", type=fraction, default=0.)
    run.add_argument("--out", type=Path, default=DATA / "results")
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
        embedder = None if args.skip_semantic_dedup else lambda: Frida(cfg.embedding)
        show(await generate(llm, CHUNKS, args.out, cfg.benchmark, args.per_kind,
                            file_hash(CHUNKS), load_embedder=embedder))


async def benchmark(cfg, args):
    if len(set(args.assistants)) != len(args.assistants):
        raise ValueError("Список ассистентов содержит дубликаты")
    if args.calibration and args.judge == "none":
        raise ValueError("Калибровка требует основного судью")
    examples = dataset_rows(args.dataset, args.split, args.per_kind)
    if args.kind:
        examples = [example for example in examples if example.dataset in args.kind]
        if not examples:
            raise ValueError("В выбранной части датасета нет вопросов указанных типов")
    corpus = file_hash(CHUNKS)
    if json.loads((args.dataset / "manifest.json").read_text())["corpus_sha256"] != corpus:
        raise ValueError("Датасет относится к другой версии чанков")
    retrieval = None
    async with LLM(Cache(CACHE), namespace=f"benchmark/{corpus}", max_retry_wait=60) as llm:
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
                            args.judge, args.calibration)
            info["example_counts"] = dict(Counter(item.dataset for item in examples))
            out = args.out / info["id"]
            logging.info("Run %s", out)
            write_json(out / "manifest.json", info)
            store = Run(out / "observations.sqlite3")
            try:
                await evaluate(llm, cfg, retrieval, store, info, examples)
            finally:
                summary = report(store.rows(info["id"]), info, out)
            show({"run": info["id"], "path": str(out),
                  "complete": sum(row["complete"] for row in summary),
                  "pending": sum(row["pending"] for row in summary)})
        finally:
            if retrieval:
                retrieval.close()


def verify_dataset(path):
    chunks = {chunk.chunk_id: chunk for chunk in read_jsonl(CHUNKS, Chunk)}
    metadata = json.loads((path / "manifest.json").read_text())
    if metadata["corpus_sha256"] != file_hash(CHUNKS):
        raise ValueError("Датасет относится к другой версии чанков")
    doc_splits = {}
    counts = Counter()
    examples = []
    for split in ("dev", "test"):
        for item in dataset_rows(path, split, None):
            verify_against_corpus(item, chunks)
            examples.append(item)
            for doc in item.gold_doc_ids:
                if doc_splits.setdefault(doc, split) != split:
                    raise ValueError("Есть пересечение исходных документов dev и test")
            counts[f"{item.dataset}/{split}"] += 1
    ids = [item.id for item in examples]
    if len(ids) != len(set(ids)) or deduplicate(examples)[1]:
        raise ValueError("Найдены повторяющиеся вопросы dev и test")
    rows = sorted(examples, key=lambda item: (item.dataset, item.split, item.id))
    if metadata["version"] != fingerprint([x.model_dump(mode="json") for x in rows]):
        raise ValueError("Контрольная сумма набора примеров изменилась")
    show(counts)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = arguments()
    cfg = settings(args.config)
    try:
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
            frida = Frida(cfg.embedding)
            logging.info("FRIDA device=%s", frida.device)
            state = build_index(args.path, CHUNKS, cfg.embedding, frida, limit=args.limit)
            show({**state, "device": frida.device, "elapsed_seconds": time.perf_counter() - started,
                  "max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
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
                write_json(args.out, result)
                show(result["summary"])
            finally:
                if retriever:
                    retriever.close()
        elif args.command == "benchmark":
            asyncio.run(benchmark(cfg, args))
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
            verify_dataset(args.dataset)
    except (LLMError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logging.info("Остановлено. Сохранённые батчи и записи доступны для продолжения.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
