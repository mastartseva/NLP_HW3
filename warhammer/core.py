import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", interpolate=False)
DATA = Path(os.environ.get("WARHAMMER_DATA", ROOT / "data")).resolve()
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class CorpusConfig(BaseModel):
    repo: str
    subset: str
    revision: str
    parquet_sha256: str
    parquet_file: str | None = None


class EmbeddingConfig(BaseModel):
    model: str
    revision: str
    max_tokens: int = Field(gt=16, le=512)
    overlap: int = Field(ge=0)
    dimension: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    device: str


class RetrievalConfig(BaseModel):
    top_k: int = Field(gt=0)
    rank_depth: int = Field(ge=10)
    rrf_c: int = Field(gt=0)
    rerank_candidates: int = Field(gt=0)
    rerank_excerpt_chars: int = Field(gt=0)
    context_chars: int = Field(gt=0)
    corrective_retry: bool = True
    max_hops: int = Field(ge=1, le=5)


class BenchmarkConfig(BaseModel):
    seed: int
    test_fraction: float = Field(gt=0, lt=1)
    generator: str
    validator: str
    judge: str
    alternate_judge: str


class Settings(BaseModel):
    corpus: CorpusConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    benchmark: BenchmarkConfig


def settings(path: Path = ROOT / "configs/default.yaml") -> Settings:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if cfg.embedding.overlap >= cfg.embedding.max_tokens - 16:
        raise ValueError("Слишком большой overlap")
    if not cfg.retrieval.top_k <= cfg.retrieval.rerank_candidates <= cfg.retrieval.rank_depth:
        raise ValueError("Требуется top_k ≤ rerank_candidates ≤ rank_depth")
    return cfg


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path: Path, schema=None):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield schema.model_validate_json(line) if schema else json.loads(line)


def atomic_lines(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            for line in lines:
                out.write(line + "\n")
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path: Path, payload):
    atomic_lines(path, [json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)])


def write_jsonl(path: Path, rows):
    atomic_lines(path, (canonical(row.model_dump(mode="json") if isinstance(row, BaseModel) else row) for row in rows))


class Document(BaseModel):
    doc_id: str
    title: str
    text: str
    source_url: str | None = None
    metadata: dict = Field(default_factory=dict)


class Chunk(Document):
    chunk_id: str
    position: int
    char_start: int
    char_end: int

    def passage(self):
        return f"{self.title}\n{self.text}"


class Hit(BaseModel):
    chunk: Chunk
    scores: dict[str, float] = Field(default_factory=dict)


class Answer(BaseModel):
    answer: str = Field(min_length=1)
    abstained: bool
    citations: list[int] = Field(default_factory=list)


class Response(BaseModel):
    assistant_id: str
    question: str
    answer: str
    abstained: bool
    retrieved: list[Hit] = Field(default_factory=list)
    context: list[Hit] = Field(default_factory=list)
    sources: list[Chunk] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    latency: float = 0
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "ok"
    diagnostics: dict = Field(default_factory=dict)
