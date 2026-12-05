"""Optional CPU retrieval encoder for hosts with limited memory."""
import os
import threading

from .core import ROOT, file_hash

MODEL = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def encoder_profile():
    name = os.getenv("WARHAMMER_ENCODER", "frida").lower()
    if name not in {"frida", "e5"}:
        raise ValueError("WARHAMMER_ENCODER должен быть frida или e5")
    return name


def retrieval_settings(cfg):
    if encoder_profile() == "frida":
        return cfg
    embedding = cfg.embedding.model_copy(update={
        "model": MODEL, "revision": REVISION, "dimension": 384, "batch_size": 4, "device": "cpu",
    })
    return cfg.model_copy(update={"embedding": embedding})


def model_file(name):
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    path = ROOT / ".cache/e5" / name
    if not path.is_file():
        path = Path(hf_hub_download(MODEL, name, revision=REVISION))
    if file_hash(path) != FILES[name]:
        raise ValueError(f"Контрольная сумма E5 не совпала: {name}")
    return path


class E5:
    device = "cpu"

    def __init__(self, cfg):
        self.cfg = cfg
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Для E5 установите requirements-e5.txt") from exc
        from tokenizers import Tokenizer

        if cfg.revision != REVISION or cfg.dimension != 384:
            raise ValueError("Несовместимая конфигурация multilingual-e5-small")
        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=cfg.max_tokens)
        self.lock = threading.Lock()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(model_file("onnx/model_quantized.onnx")), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts, task):
        import numpy as np

        prefix = {"search_query": "query", "search_document": "passage", "paraphrase": "query"}[task]
        vectors = []
        with self.lock:
            # Dynamic INT8 scales depend on batch composition. Encode each input independently.
            for tokens in self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts]):
                mask = np.array([tokens.attention_mask], dtype=np.int64)
                inputs = {"input_ids": np.array([tokens.ids], dtype=np.int64), "attention_mask": mask,
                          "token_type_ids": np.array([tokens.type_ids], dtype=np.int64)}
                hidden, = self.session.run(["last_hidden_state"], inputs)
                pooled = hidden[0, mask[0].astype(bool)].mean(axis=0)
                norm = np.linalg.norm(pooled)
                if not np.isfinite(norm) or norm == 0:
                    raise ValueError("E5 вернул некорректный вектор")
                vectors.append(pooled / norm)
        return np.asarray(vectors, dtype=np.float32).reshape(-1, 384)
