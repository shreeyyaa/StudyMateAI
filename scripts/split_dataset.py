"""Group-aware, stratified 252/48 train/validation split (architecture section 9.5).

usage: python scripts/split_dataset.py [--out data/processed] [--seed 42] [--tries 300]

Seeds seed..seed+tries-1 are tried and the most balanced split (mode, difficulty,
validator warnings) is kept, so the result is deterministic for a given seed/tries.

Reads the four source files in data/raw (read-only), writes train.jsonl, val.jsonl and
split_manifest.json to the output directory. Records are copied unchanged.

Rules:
- Validation per language: qa 5, mcq 5, explain 3, classify 3 (16 x 3 = 48).
- Records sharing a group_id are kept together. Multi-record groups (some span languages)
  always go to train, so validation is drawn only from single-record groups and no group
  can straddle the split. Records without group_id are their own group.
- Within each language x task cell, validation records are picked round-robin across
  mode x difficulty buckets after a seeded shuffle, so modes and difficulties stay mixed.
- Asserts zero overlap of ids, group ids and normalized question text between the splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studymate.data.validation import _normalize, load_jsonl, question_text, validate_records  # noqa: E402

SOURCES = ["pilot_batch_01.jsonl", "batch_02.jsonl", "batch_03.jsonl", "batch_04.jsonl"]
VAL_PER_LANG_TASK = {"qa": 5, "mcq": 5, "explain": 3, "classify": 3}
LANGS = ("en", "hi", "mr")


def group_of(r: dict) -> str:
    return r.get("group_id") or r["id"]


def split(records: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for r in records:
        groups[group_of(r)].append(r)
    singles = [v[0] for v in groups.values() if len(v) == 1]

    rng = random.Random(seed)
    val_ids = set()
    for lang in LANGS:
        for task, k in VAL_PER_LANG_TASK.items():
            cell = [r for r in singles if r["language"] == lang and r["task_type"] == task]
            rng.shuffle(cell)
            buckets = defaultdict(list)
            for r in cell:
                buckets[(r["mode"], r["difficulty"])].append(r)
            keys = sorted(buckets)
            rng.shuffle(keys)
            picked = []
            while len(picked) < k:
                progressed = False
                for key in keys:
                    if buckets[key] and len(picked) < k:
                        picked.append(buckets[key].pop())
                        progressed = True
                if not progressed:
                    raise SystemExit(f"not enough single-group records for {lang}/{task}")
            val_ids.update(r["id"] for r in picked)

    train = [r for r in records if r["id"] not in val_ids]
    val = [r for r in records if r["id"] in val_ids]
    return train, val


def check(train: list[dict], val: list[dict]) -> None:
    assert len(train) == 252 and len(val) == 48, (len(train), len(val))
    assert not {r["id"] for r in train} & {r["id"] for r in val}, "id overlap"
    assert not {group_of(r) for r in train} & {group_of(r) for r in val}, "group overlap"
    tq = {_normalize(question_text(r)) for r in train}
    vq = {_normalize(question_text(r)) for r in val}
    assert not tq & vq, "question text overlap"
    for lang in LANGS:
        for task, k in VAL_PER_LANG_TASK.items():
            n = sum(r["language"] == lang and r["task_type"] == task for r in val)
            assert n == k, (lang, task, n)


def balance_score(train: list[dict], val: list[dict]) -> float:
    """Lower is better: per-language mode balance, overall difficulty balance, validator warnings."""
    score = 0.0
    for lang in LANGS:
        v = [r for r in val if r["language"] == lang]
        score += abs(sum(r["mode"] == "study" for r in v) - len(v) / 2)
    for d in ("easy", "medium", "hard"):
        score += abs(sum(r["difficulty"] == d for r in val) - len(val) / 3)
    score += 2 * (len(validate_records(val).warnings) + len(validate_records(train).warnings))
    return score


def best_split(records: list[dict], seed: int, tries: int) -> tuple[int, list[dict], list[dict]]:
    """Deterministic: evaluate seeds seed..seed+tries-1 and keep the most balanced split."""
    best = None
    for s in range(seed, seed + tries):
        train, val = split(records, s)
        sc = balance_score(train, val)
        if best is None or sc < best[0]:
            best = (sc, s, train, val)
    return best[1], best[2], best[3]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tries", type=int, default=300, help="seeds searched for the most balanced split")
    args = ap.parse_args(argv)

    paths = [ROOT / "data" / "raw" / s for s in SOURCES]
    records = [r for p in paths for r in load_jsonl(p)]
    report = validate_records(records)
    if not report.ok:
        print(report.summary())
        return 1

    used_seed, train, val = best_split(records, args.seed, args.tries)
    check(train, val)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with (out / name).open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def counts(rows, key):
        c = defaultdict(int)
        for r in rows:
            c[r[key]] += 1
        return dict(sorted(c.items()))

    manifest = {
        "base_seed": args.seed,
        "tries": args.tries,
        "chosen_seed": used_seed,
        "sources": {p.name: sha256(p) for p in paths},
        "reviewed_records": sum(r.get("reviewed") is True for r in records),
        "note": "All records are reviewed:false drafts; this split is for a draft/demo training run.",
        "train": {"n": len(train), "language": counts(train, "language"), "task_type": counts(train, "task_type"),
                  "mode": counts(train, "mode"), "difficulty": counts(train, "difficulty")},
        "val": {"n": len(val), "language": counts(val, "language"), "task_type": counts(val, "task_type"),
                "mode": counts(val, "mode"), "difficulty": counts(val, "difficulty")},
        "val_ids": sorted(r["id"] for r in val),
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"train {len(train)} / val {len(val)} -> {out}")
    print("val:", json.dumps(manifest["val"], ensure_ascii=False))
    print("train:", json.dumps(manifest["train"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
