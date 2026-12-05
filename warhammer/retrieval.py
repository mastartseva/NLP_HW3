import logging
import math
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from .core import ROOT, Chunk, Hit, file_hash, fingerprint, read_jsonl, write_json

COLLECTION = "passages"
LOG = logging.getLogger(__name__)


def model_location(cfg):
    local = ROOT / ".cache/frida"
    if (local / "model.safetensors").exists():
        if cfg.model != "ai-forever/FRIDA" or cfg.revision != "850455b605544a944739b25f81ddf812b6e3d0d5":
            raise ValueError("Локальная копия FRIDA относится к другой ревизии")
        return str(local), {}
    return cfg.model, {"revision": cfg.revision}


def tokenizer_for(cfg):
    from transformers import AutoTokenizer

    name, kwargs = model_location(cfg)
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, **kwargs)
    if not tokenizer.is_fast:
        raise RuntimeError("Для разбиения FRIDA нужен fast tokenizer с offsets")
    return tokenizer


class Frida:
    def __init__(self, cfg):
        import torch
        from transformers import T5EncoderModel

        self.torch = torch
        self.cfg = cfg
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = cfg.device
        if self.device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()
        self.tokenizer = tokenizer_for(cfg)
        name, kwargs = model_location(cfg)
        # Load half-sized weights before moving them to unified GPU memory.
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.model = T5EncoderModel.from_pretrained(name, dtype=dtype, use_safetensors=True, **kwargs).eval()
        try:
            self.model.to(self.device)
        except (RuntimeError, NotImplementedError):
            if self.device != "mps":
                raise
            self._fallback()
        if self.model.config.d_model != cfg.dimension:
            raise ValueError("Размерность модели не согласуется с конфигурацией")

    def _fallback(self):
        LOG.warning("FRIDA не смогла продолжить на MPS. Использую CPU.")
        self.device = "cpu"
        self.model.to(device="cpu", dtype=self.torch.float32)

    def encode(self, texts: list[str], task: str):
        torch = self.torch
        inputs = self.tokenizer([f"{task}: {text}" for text in texts], truncation=True, padding=True,
                                max_length=self.cfg.max_tokens, return_tensors="pt")
        with self.lock, torch.inference_mode():
            try:
                output = self.model(**inputs.to(self.device)).last_hidden_state[:, 0]
            except (RuntimeError, NotImplementedError):
                if self.device != "mps":
                    raise
                self._fallback()
                output = self.model(**inputs.to("cpu")).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(output.float(), p=2, dim=1).cpu()
            if not torch.isfinite(vectors).all():
                raise ValueError("Энкодер вернул неконечный вектор")
            return vectors.numpy()


def create_embedder(cfg):
    from .e5 import E5, MODEL

    return E5(cfg) if cfg.model == MODEL else Frida(cfg)


def terms(text: str):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))


class BM25:
    def __init__(self, chunks: list[Chunk], k1=1.5, b=.75):
        self.chunks = chunks
        self.k1 = k1
        self.postings = defaultdict(list)
        lengths = []
        for index, chunk in enumerate(chunks):
            tokens = terms(chunk.passage())
            lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                self.postings[token].append((index, count))
        avg = max(1, sum(lengths) / max(1, len(chunks)))
        self.norms = [k1 * (1 - b + b * length / avg) for length in lengths]

    def search(self, question: str, k: int):
        scores = defaultdict(float)
        for term in sorted(set(terms(question))):
            postings = self.postings.get(term, [])
            idf = math.log1p((len(self.chunks) - len(postings) + .5) / (len(postings) + .5))
            for index, count in postings:
                scores[index] += idf * count * (self.k1 + 1) / (count + self.norms[index])
        ranked = sorted(scores, key=lambda i: (-scores[i], self.chunks[i].chunk_id))[:k]
        return [Hit(chunk=self.chunks[i], scores={"bm25": scores[i]}) for i in ranked]


def fuse(rankings: list[list[Hit]], k: int, c: int):
    merged = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            target = merged.setdefault(key, Hit(chunk=hit.chunk))
            target.scores.update({name: score for name, score in hit.scores.items() if name != "rrf"})
            target.scores["rrf"] = target.scores.get("rrf", 0) + 1 / (c + rank)
    return sorted(merged.values(), key=lambda hit: (-hit.scores["rrf"], hit.chunk.chunk_id))[:k]


def index_identity(chunks: Path, cfg):
    return fingerprint({"chunks": file_hash(chunks), "embedding": cfg.model_dump(exclude={"batch_size", "device"})})


def build_index(path: Path, chunks_file: Path, cfg, embedder, limit=None, resume_every=1):
    import itertools

    from qdrant_client import QdrantClient, models

    identity = index_identity(chunks_file, cfg)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / "checkpoint.json"
    started = time.perf_counter()
    client = QdrantClient(path=str(path))
    try:
        if checkpoint.exists():
            import json
            state = json.loads(checkpoint.read_text())
            if state["identity"] != identity:
                raise ValueError("Индекс относится к другой версии. Укажите отдельный путь индекса.")
        else:
            if client.collection_exists(COLLECTION) and client.count(COLLECTION, exact=True).count:
                raise ValueError("Найдена непустая коллекция Qdrant без контрольной точки")
            if not client.collection_exists(COLLECTION):
                client.create_collection(COLLECTION, vectors_config=models.VectorParams(
                    size=cfg.dimension, distance=models.Distance.COSINE))
            state = {"identity": identity, "processed": 0, "complete": False}
            write_json(checkpoint, state)
        collection = client.get_collection(COLLECTION)
        vectors = collection.config.params.vectors
        if vectors.size != cfg.dimension or vectors.distance != models.Distance.COSINE:
            raise ValueError("Индекс имеет несовместимую размерность или метрику")
        existing = client.count(COLLECTION, exact=True).count
        if existing < state["processed"] or (state["complete"] and existing != state["processed"]):
            raise ValueError("Счётчик индекса не согласуется с контрольной точкой")
        if limit is not None and limit < state["processed"]:
            raise ValueError("В индексе уже больше чанков, чем указано в --limit")
        if state["complete"]:
            return state
        rows = itertools.islice(read_jsonl(chunks_file, Chunk), state["processed"], None)
        current = state["processed"]
        ceiling = max(0, limit - current) if limit is not None else None
        batch_no = 0
        while ceiling is None or ceiling > 0:
            size = cfg.batch_size if ceiling is None else min(cfg.batch_size, ceiling)
            batch = list(itertools.islice(rows, size))
            if not batch:
                break
            vectors = embedder.encode([chunk.passage() for chunk in batch], "search_document")
            client.upsert(COLLECTION, points=[
                models.PointStruct(id=chunk.chunk_id, vector=vector.tolist(), payload=chunk.model_dump())
                for chunk, vector in zip(batch, vectors, strict=True)
            ], wait=True)
            current += len(batch)
            batch_no += 1
            state["processed"] = current
            if ceiling is not None:
                ceiling -= len(batch)
            if batch_no % resume_every == 0:
                write_json(checkpoint, state)
            if batch_no % 25 == 0:
                LOG.info("Индексировано %s чанков за %.1f с", current, time.perf_counter() - started)
        if current == 0:
            raise ValueError("Нельзя завершить индекс для пустого корпуса")
        if client.count(COLLECTION, exact=True).count != current:
            raise ValueError("Число уникальных точек Qdrant не совпадает с числом чанков")
        state["complete"] = next(rows, None) is None
        write_json(checkpoint, state)
        return state
    finally:
        client.close()


class Retrieval:
    def __init__(self, path: Path, chunks_file: Path, vectors_cfg, cfg, allow_partial=False,
                 embedder=None):
        import json

        from qdrant_client import QdrantClient

        self.cfg = cfg
        state = json.loads((path / "checkpoint.json").read_text())
        if state["identity"] != index_identity(chunks_file, vectors_cfg):
            raise ValueError("Индекс устарел. Пересоберите его под новой версией корпуса.")
        if not state["complete"] and not allow_partial:
            raise ValueError("Индекс ещё не завершён")
        self.embedder = embedder if embedder is not None else create_embedder(vectors_cfg)
        self.client = QdrantClient(path=str(path))
        try:
            if self.client.count(COLLECTION, exact=True).count != state["processed"]:
                raise ValueError("Счётчик индекса не согласуется с контрольной точкой")
            import itertools
            chunks = list(itertools.islice(read_jsonl(chunks_file, Chunk), state["processed"]))
            self.bm25 = BM25(chunks)
            from .evidence import ArticleEvidence
            self.evidence = ArticleEvidence(chunks)
        except BaseException:
            self.client.close()
            raise
        self.lock = threading.Lock()

    def close(self):
        self.client.close()

    def dense(self, question, k):
        vector = self.embedder.encode([question], "search_query")[0].tolist()
        with self.lock:
            points = self.client.query_points(COLLECTION, query=vector, limit=k, with_payload=True).points
        return [Hit(chunk=Chunk.model_validate(point.payload), scores={"dense": point.score}) for point in points]

    def hybrid(self, question, k):
        return fuse([self.dense(question, k), self.bm25.search(question, k)], k, self.cfg.rrf_c)
