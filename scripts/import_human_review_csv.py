#!/usr/bin/env python3
"""Convert the blinded final-run CSV to the JSONL format accepted by human-review."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('jsonl_path', type=Path)
    args = parser.parse_args()

    with args.csv_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 70:
        raise SystemExit(f'Expected exactly 70 blinded reviews; found {len(rows)}.')
    ids = [row.get('review_id', '') for row in rows]
    if any(not value for value in ids) or len(set(ids)) != 70:
        raise SystemExit('Missing or duplicate review_id; no output written.')
    missing = [row['review_id'] for row in rows if row.get('human_correctness', '').strip() not in {'0', '1'}]
    if missing:
        raise SystemExit(f'{len(missing)} reviews still need human_correctness 0 or 1; no output written.')

    args.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with args.jsonl_path.open('w', encoding='utf-8') as stream:
        for row in rows:
            record = {
                'review_id': row['review_id'],
                'human_correctness': int(row['human_correctness'].strip()),
                'comment': row.get('comment', '').strip(),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(f'Wrote {len(rows)} human labels to {args.jsonl_path}')


if __name__ == '__main__':
    main()
