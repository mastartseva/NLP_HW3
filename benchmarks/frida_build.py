"""Encode contiguous corpus partitions, then assemble a verified full FRIDA index."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from warhammer.core import Chunk, read_jsonl, settings
from warhammer.index_check import verify_index
from warhammer.retrieval import Frida, build_index, index_identity


def bounds(size, part, parts):
    if not 0 <= part < parts <= size:
        raise ValueError("Invalid partition number or empty partition")
    return size * part // parts, size * (part + 1) // parts


def encode_part(chunks, destination, part, parts, config):
    rows = list(read_jsonl(chunks, Chunk))
    start, end = bounds(len(rows), part, parts)
    encoder = Frida(config)
    device = encoder.device
    selected = rows[start:end]
    vectors = np.empty((len(selected), config.dimension), dtype=np.float32)
    for i in range(0, len(selected), config.batch_size):
        batch = selected[i:i + config.batch_size]
        block = encoder.encode([c.passage() for c in batch], "search_document")
        if encoder.device != device:
            raise ValueError("Encoder changed device within a partition. Retry the part on CPU.")
        if block.shape != (len(batch), config.dimension) or block.dtype != np.float32:
            raise ValueError("Unexpected FRIDA vector shape or dtype")
        if not np.allclose(np.linalg.norm(block, axis=1), 1, rtol=0, atol=1e-4):
            raise ValueError("Invalid FRIDA vector norm")
        vectors[i:i + len(batch)] = block
        if i % (20 * config.batch_size) == 0:
            print(f"Partition {part + 1}/{parts}: {i + len(batch)}/{len(selected)}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"part-{part}.npz"
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp) / path.name
        np.savez(staging, vectors=vectors, ids=[c.chunk_id for c in selected],
                 identity=index_identity(chunks, config), device=device)
        staging.replace(path)


def load_parts(chunks, directory, parts, config):
    rows = list(read_jsonl(chunks, Chunk))
    identity = index_identity(chunks, config)
    vectors = np.empty((len(rows), config.dimension), dtype=np.float32)
    devices = set()
    for part in range(parts):
        start, end = bounds(len(rows), part, parts)
        with np.load(directory / f"part-{part}.npz", allow_pickle=False) as saved:
            block = saved["vectors"]
            if (str(saved["identity"]) != identity or saved["ids"].tolist() != [c.chunk_id for c in rows[start:end]]
                    or block.dtype != np.float32 or block.shape != (end - start, config.dimension)
                    or not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-4)):
                raise ValueError(f"Invalid source, IDs or vectors in partition {part}")
            vectors[start:end] = block
            devices.add(str(saved["device"]))
    if len(devices) != 1:
        raise ValueError("Partitions used different encoder devices")
    return rows, vectors, devices.pop()


def assemble(chunks, directory, parts, config, destination):
    rows, vectors, device = load_parts(chunks, directory, parts, config)

    class EncodedPassages:
        cursor = 0

        def encode(self, texts, task):
            start = self.cursor
            self.cursor += len(texts)
            if task != "search_document" or texts != [row.passage() for row in rows[start:self.cursor]]:
                raise ValueError("Passages differ from the encoded corpus order")
            return vectors[start:self.cursor]

    if destination.exists():
        raise FileExistsError(f"Index already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "index"
        build_index(stage, chunks, config.model_copy(update={"batch_size": 128}), EncodedPassages())
        verified = verify_index(stage, chunks, config)
        stage.rename(destination)
    verified.update(parts=parts, encoding_device=device)
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("encode", "assemble"))
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--parts", type=int, required=True)
    parser.add_argument("--part", type=int)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    cfg = settings().embedding.model_copy(update={"device": args.device})
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cfg = cfg.model_copy(update={"batch_size": args.batch_size})
    if args.operation == "encode" and args.part is not None:
        encode_part(args.chunks, args.directory, args.part, args.parts, cfg)
    elif args.operation == "assemble" and args.index:
        print(json.dumps(assemble(args.chunks, args.directory, args.parts, cfg, args.index), indent=2))
    else:
        parser.error("--part is required to encode and --index is required to assemble")
