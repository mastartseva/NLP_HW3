from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest

from warhammer.core import Chunk, Document, Hit, settings, write_jsonl
from warhammer.corpus import chunks_for, clean, clean_rows
from warhammer.index_check import verify_index
from warhammer.retrieval import BM25, Retrieval, build_index, fuse


def chunk(title, text, i):
    return Chunk(title=title, doc_id=f"doc-{i}", text=text, position=0, char_start=0,
                 char_end=len(text), chunk_id=str(uuid5(NAMESPACE_URL, f"fixture-{i}")))


def test_clean_and_ids():
    source = {"repo": "test/data", "subset": "test"}
    rows = [{"page": "А", "content": "<!--мусор-->\r\n## Раздел\r\n\r\nЁж"},
            {"page": "Б", "content": "## Раздел\n\nЁж"},
            {"page": "В", "content": ""}]
    docs, stats = clean_rows(rows, source)
    assert stats == {"raw": 3, "duplicates": 1, "empty": 1}
    assert docs[0].text == "## Раздел\n\nЁж"
    assert docs[0].metadata["duplicate_titles"] == ["Б"]
    assert docs == clean_rows(list(reversed(rows)), source)[0]
    assert clean("a\u200bb\n [править]") == "ab"


class CharacterTokenizer:
    def __call__(self, text, add_special_tokens=True, **kwargs):
        return {"input_ids": list(text) + (["EOS"] if add_special_tokens else []),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_chunk_offsets_and_overlap():
    doc = Document(doc_id="doc", title="T", text="а" * 55 + "\n" + "б" * 90)
    tokenizer = CharacterTokenizer()
    rows = list(chunks_for(doc, tokenizer, 50, 6))
    assert rows == list(chunks_for(doc, tokenizer, 50, 6))
    assert len({row.chunk_id for row in rows}) == len(rows)
    assert rows[-1].char_end == len(doc.text)
    for i, row in enumerate(rows):
        assert doc.text[row.char_start:row.char_end] == row.text
        assert i == row.position
        assert len(tokenizer("search_document: " + row.passage())["input_ids"]) <= 50
    assert all(a.char_end - b.char_start == 6 for a, b in zip(rows, rows[1:]))


def test_bm25_and_rank_fusion():
    a, b, c = [chunk(x, text, i) for i, (x, text) in enumerate([
        ("Фенрис", "Снег и волки"), ("Ваал", "Ангелы"), ("Волки", "Лёд и снег")
    ])]
    bm25 = BM25([a, b, c])
    assert bm25.search("ЛЕД", 1)[0].chunk == c
    assert bm25.search("несуществующее", 9) == []
    dense = [Hit(chunk=x, scores={"dense": .6 - i * .1}) for i, x in enumerate([b, a])]
    sparse = bm25.search("снег", 3)
    result = fuse([dense, sparse], 3, 60)
    assert result[0].chunk == a
    assert set(result[0].scores) == {"dense", "bm25", "rrf"}
    sparse_rank = next(i for i, h in enumerate(sparse, 1) if h.chunk == a)
    assert result[0].scores["rrf"] == pytest.approx(1 / 62 + 1 / (60 + sparse_rank))
    assert len({h.chunk.chunk_id for h in result}) == 3


class ToyEmbedder:
    @staticmethod
    def encode(inputs, task):
        return np.array([[1.0, 0.] if "Фенрис" in value else [0., 1.] for value in inputs])


def test_real_qdrant_index_resume(tmp_path):
    cfg = settings()
    cfg.embedding.dimension = 2
    cfg.embedding.batch_size = 1
    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [chunk("Фенрис", "Волки", 1), chunk("Ваал", "Ангелы", 2)])
    embed = ToyEmbedder()
    index = tmp_path / "index"
    assert build_index(index, chunks, cfg.embedding, embed, limit=1)["processed"] == 1
    with pytest.raises(ValueError, match="не завершён"):
        Retrieval(index, chunks, cfg.embedding, cfg.retrieval, embedder=embed)
    assert build_index(index, chunks, cfg.embedding, embed)["complete"]
    assert build_index(index, chunks, cfg.embedding, embed)["processed"] == 2
    assert verify_index(index, chunks, cfg.embedding)["verified_ids_payloads_vectors"] == 2
    lookup = Retrieval(index, chunks, cfg.embedding, cfg.retrieval, embedder=embed)
    try:
        assert lookup.dense("Фенрис", 2)[0].chunk.title == "Фенрис"
        assert lookup.hybrid("Фенрис", 2)[0].chunk.title == "Фенрис"
    finally:
        lookup.close()
    from contextlib import closing
    from qdrant_client import QdrantClient

    with closing(QdrantClient(path=str(index))) as client:
        client.set_payload("passages", {"title": "ошибка хранения"}, [chunk("Фенрис", "Волки", 1).chunk_id])
    with pytest.raises(ValueError, match="содержимое"):
        verify_index(index, chunks, cfg.embedding)
    write_jsonl(chunks, [chunk("Иная версия", "Текст", 3)])
    with pytest.raises(ValueError, match="устарел"):
        Retrieval(index, chunks, cfg.embedding, cfg.retrieval, embedder=embed)


def test_index_at_exact_limit_and_duplicate_ids(tmp_path):
    cfg = settings().embedding
    cfg.dimension = 2
    chunks = tmp_path / "chunks.jsonl"
    item = chunk("Фенрис", "Снег", 1)
    write_jsonl(chunks, [item])
    assert build_index(tmp_path / "index", chunks, cfg, ToyEmbedder(), limit=1)["complete"]
    write_jsonl(chunks, [item, item])
    with pytest.raises(ValueError, match="уникальных"):
        build_index(tmp_path / "duplicates", chunks, cfg, ToyEmbedder())


def test_pinned_download_is_checked_before_processing(tmp_path, monkeypatch):
    from warhammer.corpus import prepare

    cfg = settings().corpus
    local = tmp_path / "unexpected.parquet"
    local.write_bytes(b"incorrect snapshot")

    def download(repo, name, *, repo_type, revision):
        assert (repo, name, repo_type, revision) == (cfg.repo, cfg.parquet_file, "dataset", cfg.revision)
        return str(local)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(cfg, tmp_path / "processed", None)
    assert not (tmp_path / "processed").exists()


def test_e5_profile_keeps_frida_corpus_and_index_separate(monkeypatch, tmp_path):
    from warhammer.e5 import MODEL, retrieval_settings
    from warhammer.retrieval import index_identity

    monkeypatch.setenv("WARHAMMER_ENCODER", "e5")
    cfg = settings()
    alt = retrieval_settings(cfg)
    assert (alt.embedding.model, alt.embedding.dimension) == (MODEL, 384)
    assert cfg.embedding.model == "ai-forever/FRIDA"
    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [chunk("Фенрис", "Волки", 1)])
    assert index_identity(chunks, cfg.embedding) != index_identity(chunks, alt.embedding)
