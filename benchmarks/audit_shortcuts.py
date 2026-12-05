"""Regenerate the whole-article candidate search for the MultiHopQA review."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from warhammer.core import DATA, ROOT, file_hash, read_jsonl, write_json

# A candidate must mention a starting entity and a possible spelling of the endpoint.
# Distances help locate passages. Mentions on opposite ends of an article still count.
RULES = {
    "166f1f": (r"карнодон|карнадон|carnodon", r"(?:трех|три|3) с половиной|3500|3 500|3 5 тысяч"),
    "3ae5bf": (r"duty calls|зов долг[ау]", r"(?:13|тринадцат\w*) (?:го |й )?(?:черн|крестов)|черн\w* крестов\w* поход"),
    "451a14-original": (r"авентин|aventine", r"валери|valeri"),
    "451a14": (r"авентин|aventine", r"(?:ок[оауе]|оком) ужас|звезд\w* гало|halo stars|eye of terror"),
    "8134f9": (r"комм?одус|commodus|\bвок(?:а|у|ом|е)?\b|\bvoke\b", r"руфус|rufus"),
    "8d3e9a": (r"гекат|hecat|hekat", r"обскур|obscur"),
    "a6ecce-original": (r"корвид[еэ]|corvidae|corvide", r"\bxix\b|\b19\b|девятнадцат"),
    "a6ecce": (r"лицеед|лицеяд|face ?eater", r"кочев|номад|nomad"),
    "a82c45": (r"калдерис|кальдерис|calderis", r"селенон|selenon|seleno[nm]"),
    "b23b80": (r"краатос|хамат|краатус|kraatos|hamath", r"(?:высш|верховн)\w* лорд|high lords"),
    "bec535": (r"клибо|klibo|clibo", r"порт\w* (?:гнев|ярост)|port wrath"),
    "f59ffc": (r"ферви[оу]|феррвиус|fervious|fervius|васенрул|vasenrul", r"\b384\b|триста восемьдесят четв"),
}


def normalized(text):
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")).strip()


def scan(documents, old, reviewed):
    originals = {row["id"][:17]: row for row in read_jsonl(old / "multihopqa/test.jsonl")}
    new_ids = {row["id"] for row in read_jsonl(reviewed / "multihopqa/test.jsonl")}
    review = json.loads((ROOT / "results/test-review-v2.json").read_text())
    replacements = {r["original_id"]: r["reviewed_id"] for r in review["items"]}
    scans = {}
    for key, (left, right) in RULES.items():
        prefix = "multihopqa-" + key.split("-")[0]
        original_id = originals[prefix]["id"]
        identity = original_id if key.endswith("-original") else replacements[original_id]
        if not key.endswith("-original") and identity not in new_ids:
            raise ValueError(f"Missing reviewed example {identity}")
        scans[key] = {"id": identity, "left_pattern": left, "right_pattern": right,
                      "documents_with_start": 0, "candidates": []}
    count = 0
    for doc in read_jsonl(documents):
        count += 1
        aliases = doc.get("metadata", {}).get("duplicate_titles", [])
        body = normalized(" ".join([doc["title"], *aliases, doc["text"]]))
        for entry in scans.values():
            lhs = list(re.finditer(entry["left_pattern"], body))
            if not lhs:
                continue
            entry["documents_with_start"] += 1
            rhs = list(re.finditer(entry["right_pattern"], body))
            if rhs:
                a, b = min(((x.start(), y.start()) for x in lhs for y in rhs), key=lambda xy: abs(xy[0] - xy[1]))
                entry["candidates"].append({
                    "doc_id": doc["doc_id"], "title": doc["title"],
                    "start_context": body[max(0, a - 64):a + 110],
                    "endpoint_context": body[max(0, b - 64):b + 110],
                })
    return {"documents": count, "documents_sha256": file_hash(documents),
            "old_version": json.loads((old / "manifest.json").read_text())["version"],
            "reviewed_version": json.loads((reviewed / "manifest.json").read_text())["version"],
            "scans": scans}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, scan(DATA / "processed/documents.jsonl", ROOT / "benchmarks/candidate-v2",
                              ROOT / "benchmarks/reviewed-v2"))
