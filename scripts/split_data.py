#!/usr/bin/env python3
"""
Split the processed training data into a train set and a fixed, stratified
held-out eval set, BEFORE any training happens.

Why stratified: a random split could easily under-represent the smaller
categories (hallucination_trap, ambiguous_needs_clarification, multi_tool_needed
are 80/60/60 examples vs. 400 for correct_single_tool). A plain random sample
of 80 held-out examples could end up with very few hallucination-trap cases,
making that metric noisy. Sampling proportionally from each category keeps
the eval set representative and keeps per-category metrics meaningful.

Usage:
    python3 split_data.py --input data/processed/train_messages.jsonl \
        --train-out data/processed/train.jsonl \
        --eval-out data/processed/eval_holdout.jsonl \
        --holdout-size 80 --seed 42

The split is deterministic (seeded) so re-running this script reproduces the
exact same eval set -- important so the "held-out" set never silently drifts
between runs.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Stratified train/eval split.")
    parser.add_argument("--input", default="data/processed/train_messages.jsonl")
    parser.add_argument("--train-out", default="data/processed/train.jsonl")
    parser.add_argument("--eval-out", default="data/processed/eval_holdout.jsonl")
    parser.add_argument("--holdout-size", type=int, default=80,
                         help="Total number of examples to hold out across all categories")
    parser.add_argument("--min-per-category", type=int, default=5,
                         help="Floor on how many examples per category land in the eval set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    by_category = defaultdict(list)
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            by_category[obj["category"]].append(obj)

    total = sum(len(v) for v in by_category.values())
    if args.holdout_size >= total:
        raise SystemExit(f"holdout-size ({args.holdout_size}) must be smaller than total examples ({total})")

    # Proportional allocation per category, with a floor, then adjust rounding
    # error so the per-category allocations sum exactly to holdout_size.
    raw_alloc = {
        cat: max(args.min_per_category, round(len(items) / total * args.holdout_size))
        for cat, items in by_category.items()
    }
    diff = args.holdout_size - sum(raw_alloc.values())
    # Distribute any rounding leftover/deficit onto the largest category
    # (correct_single_tool) since it can absorb +/- a few examples without
    # meaningfully changing its eval coverage.
    largest_cat = max(by_category, key=lambda c: len(by_category[c]))
    raw_alloc[largest_cat] += diff

    train_examples = []
    eval_examples = []
    for cat, items in by_category.items():
        shuffled = items[:]
        rng.shuffle(shuffled)
        n_eval = raw_alloc[cat]
        if n_eval > len(shuffled):
            raise SystemExit(f"category '{cat}' has only {len(shuffled)} examples, "
                              f"cannot hold out {n_eval}")
        eval_examples.extend(shuffled[:n_eval])
        train_examples.extend(shuffled[n_eval:])

    rng.shuffle(train_examples)
    rng.shuffle(eval_examples)

    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.train_out, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")
    with open(args.eval_out, "w") as f:
        for ex in eval_examples:
            f.write(json.dumps(ex) + "\n")

    train_cat_counts = defaultdict(int)
    eval_cat_counts = defaultdict(int)
    for ex in train_examples:
        train_cat_counts[ex["category"]] += 1
    for ex in eval_examples:
        eval_cat_counts[ex["category"]] += 1

    print(f"Total examples: {total}")
    print(f"Train set: {len(train_examples)} -> {args.train_out}")
    print(f"  {dict(train_cat_counts)}")
    print(f"Eval (held-out) set: {len(eval_examples)} -> {args.eval_out}")
    print(f"  {dict(eval_cat_counts)}")

    # Sanity check: no id appears in both splits.
    train_ids = {ex["id"] for ex in train_examples}
    eval_ids = {ex["id"] for ex in eval_examples}
    overlap = train_ids & eval_ids
    if overlap:
        raise SystemExit(f"ERROR: {len(overlap)} ids appear in both splits: {list(overlap)[:10]}")
    print("Sanity check passed: no overlap between train and eval sets.")


if __name__ == "__main__":
    main()
