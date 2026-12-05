import json
from collections import Counter

import pytest

from warhammer.core import ROOT
from warhammer.experiment import calibration_examples, load_dataset_snapshot
from warhammer.protocol import check_final_dataset


@pytest.fixture
def snapshot():
    folder = ROOT / "benchmarks/candidate-v2"
    digest = json.loads((folder / "manifest.json").read_text())["corpus_sha256"]
    return load_dataset_snapshot(folder, digest)[1]


def test_candidate_protocol(snapshot):
    check_final_dataset(snapshot)
    test = [row for row in snapshot if row.split == "test"]
    sample = calibration_examples(test, 42, .2)
    assert Counter(row.dataset for row in test if row.id in sample) == {kind: 2 for kind in {r.dataset for r in test}}
    assert sample == calibration_examples(list(reversed(test)), 42, .2)
    assert all(not row.should_abstain for row in test if row.label == "false_premise")


@pytest.mark.parametrize("issue", ["size", "balance", "reused_question", "reused_document"])
def test_candidate_protocol_rejects_contamination(snapshot, issue):
    pos = next(i for i, row in enumerate(snapshot) if row.split == "test" and row.label == "invented_entity")
    if issue == "size":
        snapshot.pop(pos)
    else:
        dev = next(row for row in snapshot if row.split == "dev" and row.gold_doc_ids)
        changes = {"balance": {"label": "insufficient"}, "reused_question": {"question": dev.question},
                   "reused_document": {"gold_doc_ids": dev.gold_doc_ids}}
        snapshot[pos] = snapshot[pos].model_copy(update=changes[issue])
    with pytest.raises(ValueError):
        check_final_dataset(snapshot)


def test_candidate_test_is_reserved_until_release(snapshot):
    from warhammer.experiment import check_split_access
    with pytest.raises(ValueError, match="status=released"):
        check_split_access({"status": "candidate"}, "test")
    check_split_access({"status": "candidate"}, "dev")
    check_split_access({"status": "released"}, "test")
    check_split_access({}, "test")  # Archived pilot manifests predate release status.
