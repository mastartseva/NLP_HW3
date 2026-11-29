import json
import sys
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest
from filelock import FileLock
from openai import AsyncOpenAI

from warhammer import __main__ as cli
from warhammer.core import Chunk, file_hash, write_jsonl
from warhammer.datasets import Draft, Evidence, as_example, export_dataset
from warhammer.llm import retry_delay


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks.jsonl"
    dataset = tmp_path / "pilot"
    quote = "На Фенрисе живут волки."
    chunk = Chunk(doc_id="d1", chunk_id="c1", title="Фенрис", text=quote, char_start=0,
                  char_end=len(quote), position=0)
    write_jsonl(chunks, [chunk])
    draft = Draft(question="Кто живёт на Фенрисе?", gold_answer="Волки",
                  evidence=[Evidence(chunk_id="c1", quote=quote)])
    example = as_example("retrievalqa", draft, {"c1": chunk}, {})
    export_dataset(dataset, [example], cli.settings().benchmark, file_hash(chunks))
    monkeypatch.setattr(cli, "CHUNKS", chunks)
    monkeypatch.setattr(cli, "CACHE", tmp_path / "cache.sqlite3")
    return dataset


def test_benchmark_quota_lock_and_resume_over_http(pilot, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLOUDRU_FREE_CONFIRMED", "true")
    monkeypatch.setenv("CLOUDRU_API_KEY", "fixture")
    requests = []

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, headers={"retry-after": "120"}, json={"error": {"message": "quota"}})
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"answer":"Волки","abstained":false,"citations":[]}'}}],
        })

    def client(**kwargs):
        return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr("warhammer.llm.AsyncOpenAI", client)
    out = tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", ["warhammer", "benchmark", "--dataset", str(pilot), "--out", str(out),
                                     "--assistants", "baseline-cloudru", "--judge", "none"])
    assert cli.main() == 3
    partial = json.loads(capsys.readouterr().out)
    assert partial["pending"] == 1
    run = out / partial["run"]
    assert json.loads((run / "errors.json").read_text())[0]["error"]["retry_after_seconds"] == 120
    with FileLock(run / ".benchmark.lock"):
        assert cli.main() == 1
    assert len(requests) == 1
    assert cli.main() == 0
    complete = json.loads(capsys.readouterr().out)
    assert complete["run"] == partial["run"] and complete["complete"] == 1 and complete["pending"] == 0
    assert cli.main() == 0
    assert len(requests) == 2


@pytest.mark.parametrize("command", ["verify-data", "search-eval", "benchmark"])
def test_cli_rejects_modified_snapshot(pilot, monkeypatch, caplog, command):
    path = pilot / "retrievalqa/dev.jsonl"
    row = json.loads(path.read_text())
    row["gold_answer"] = "Изменили эталон"
    write_jsonl(path, [row])
    extra = {"benchmark": ["--assistants", "baseline-cloudru"], "search-eval": ["--bm25-only"]}
    monkeypatch.setattr(sys, "argv", ["warhammer", command, "--dataset", str(pilot), *extra.get(command, [])])
    assert cli.main() == 1
    assert "Контрольная сумма" in caplog.text


def test_retry_after_date_and_invalid_values():
    deadline = datetime.now(timezone.utc) + timedelta(hours=1)
    assert 3590 < retry_delay(format_datetime(deadline, usegmt=True)) <= 3600
    for header in (None, "-10", "NaN", "Infinity", "invalid"):
        assert retry_delay(header) == 2.0
