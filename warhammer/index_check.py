import json
from contextlib import closing
from itertools import batched

import numpy as np
from qdrant_client import QdrantClient, models

from .core import Chunk, file_hash, read_jsonl
from .retrieval import COLLECTION, index_identity


def verify_index(path, chunks_file, cfg):
    state = json.loads((path / "checkpoint.json").read_text())
    if not state["complete"] or state["identity"] != index_identity(chunks_file, cfg):
        raise ValueError("Индекс не завершён или не соответствует корпусу и модели")
    seen = set()
    max_error = 0.0
    with closing(QdrantClient(path=str(path))) as client:
        params = client.get_collection(COLLECTION).config.params.vectors
        if params.size != cfg.dimension or params.distance != models.Distance.COSINE:
            raise ValueError("Параметры коллекции не соответствуют конфигурации")
        for batch in batched(read_jsonl(chunks_file, Chunk), 128):
            ids = [chunk.chunk_id for chunk in batch]
            points = {point.id: point for point in client.retrieve(
                COLLECTION, ids, with_vectors=True, with_payload=True)}
            for chunk in batch:
                point = points.get(chunk.chunk_id)
                if chunk.chunk_id in seen or point is None or point.payload != chunk.model_dump():
                    raise ValueError(f"Некорректный ID или содержимое чанка {chunk.chunk_id}")
                vector = np.asarray(point.vector, dtype=np.float32)
                error = abs(float(np.linalg.norm(vector)) - 1)
                if vector.shape != (cfg.dimension,) or not np.isfinite(error) or error > 1e-4:
                    raise ValueError(f"Некорректный вектор для чанка {chunk.chunk_id}")
                max_error = max(max_error, error)
                seen.add(chunk.chunk_id)
        if not seen or len(seen) != state["processed"] or len(seen) != client.count(COLLECTION, exact=True).count:
            raise ValueError("Число чанков корпуса, коллекции и контрольной точки различается")
    return {"complete": True, "verified_ids_payloads_vectors": len(seen), "dimension": cfg.dimension,
            "model": cfg.model, "revision": cfg.revision, "chunks_sha256": file_hash(chunks_file),
            "index_identity": state["identity"], "maximum_unit_norm_error": max_error}
