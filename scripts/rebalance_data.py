#!/usr/bin/env python3
"""
Rebalance the training set toward a target "call a tool" vs. "don't call a
tool" ratio, by downsampling the largest over-represented category.

WHY: eval showed false-positive tool-call rate climbing monotonically with
training exposure (3.45% baseline -> 13.79% epoch1 -> 17.24% epoch2 ->
20.69% epoch3), even producing a hallucinated tool name by epoch 2. The
training set is ~64% "call a tool" examples (correct_single_tool +
multi_tool_needed) vs. ~36% "don't call a tool" examples (no_tool_needed +
hallucination_trap + ambiguous_needs_clarification). Any fine-tuning on that
skew nudges the model's prior toward over-triggering. This script
downsamples `correct_single_tool` (by far the largest category, and the
most redundant -- it's 10 tools x ~35 near-identical-structure examples
each) to hit a target ratio, WITHOUT touching the smaller categories (which
are the ones actually teaching restraint) and WITHOUT touching
eval_holdout.jsonl at all -- that must stay representative of realistic
usage, not rebalanced.

Downsampling correct_single_tool is done stratified by tool name, so all 10
tools stay proportionally represented after the cut, rather than risking a
random sample that happens to drop one tool's examples disproportionately.

Usage:
    python3 rebalance_data.py --input data/processed/train.jsonl \
        --output data/processed/train_rebalanced.jsonl \
        --target-tool-call-fraction 0.5 --seed 42
"""

import argparse
import json
import random
from collections import defaultdict

TOOL_CALL_CATEGORIES = {"correct_single_tool", "multi_tool_needed"}
ZERO_CALL_CATEGORIES = {"no_tool_needed", "hallucination_trap", "ambiguous_needs_clarification"}
DOWNSAMPLE_CATEGORY = "correct_single_tool"  # the only category with enough redundancy to safely cut


def get_tool_name(example: dict) -> str:
    """For a correct_single_tool example, extract the single tool's name
    (used to stratify the downsample across all 10 tools)."""
    tool_calls = example["messages"][1].get("tool_calls", [])
    if tool_calls:
        return tool_calls[0]["function"]["name"]
    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser(description="Rebalance training data toward a target tool-call fraction.")
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/train_rebalanced.jsonl")
    parser.add_argument("--target-tool-call-fraction", type=float, default=0.5,
                         help="Target fraction of examples that are 'call a tool' categories, after downsampling")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    examples = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))

    by_category = defaultdict(list)
    for ex in examples:
        by_category[ex["category"]].append(ex)

    zero_call_total = sum(len(by_category[c]) for c in ZERO_CALL_CATEGORIES if c in by_category)
    other_tool_call_total = sum(
        len(by_category[c]) for c in TOOL_CALL_CATEGORIES if c in by_category and c != DOWNSAMPLE_CATEGORY
    )
    downsample_pool = by_category.get(DOWNSAMPLE_CATEGORY, [])

    T = args.target_tool_call_fraction
    if not (0 < T < 1):
        raise SystemExit("--target-tool-call-fraction must be strictly between 0 and 1")

    # Solve (d + other_tool_call_total) / (d + other_tool_call_total + zero_call_total) = T for d
    target_d = round(T * zero_call_total / (1 - T) - other_tool_call_total)
    target_d = max(0, min(target_d, len(downsample_pool)))

    print(f"Before rebalancing: {DOWNSAMPLE_CATEGORY}={len(downsample_pool)}, "
          f"other tool-call categories={other_tool_call_total}, zero-call categories={zero_call_total}")
    print(f"Target: downsample {DOWNSAMPLE_CATEGORY} from {len(downsample_pool)} to {target_d} "
          f"to hit tool-call fraction={T}")

    if target_d >= len(downsample_pool):
        print(f"WARNING: target downsample count ({target_d}) >= current count "
              f"({len(downsample_pool)}) -- nothing to downsample, writing input unchanged.")
        kept_downsample = downsample_pool
    else:
        # Stratify by tool name so all 10 tools stay proportionally represented.
        by_tool = defaultdict(list)
        for ex in downsample_pool:
            by_tool[get_tool_name(ex)].append(ex)

        kept_downsample = []
        tool_names = sorted(by_tool.keys())
        n_tools = len(tool_names)
        base_per_tool = target_d // n_tools
        remainder = target_d - base_per_tool * n_tools
        for i, tool_name in enumerate(tool_names):
            pool = by_tool[tool_name][:]
            rng.shuffle(pool)
            n_take = base_per_tool + (1 if i < remainder else 0)
            n_take = min(n_take, len(pool))
            kept_downsample.extend(pool[:n_take])

    rebalanced = kept_downsample[:]
    for category, items in by_category.items():
        if category != DOWNSAMPLE_CATEGORY:
            rebalanced.extend(items)
    rng.shuffle(rebalanced)

    final_counts = defaultdict(int)
    for ex in rebalanced:
        final_counts[ex["category"]] += 1
    final_tool_call = sum(final_counts[c] for c in TOOL_CALL_CATEGORIES)
    final_total = len(rebalanced)

    print(f"\nAfter rebalancing: {len(rebalanced)} total examples")
    print(f"  Category counts: {dict(final_counts)}")
    print(f"  Actual tool-call fraction: {final_tool_call / final_total:.3f} (target was {T})")

    with open(args.output, "w") as f:
        for ex in rebalanced:
            f.write(json.dumps(ex) + "\n")
    print(f"\nWrote rebalanced training set to {args.output}")


if __name__ == "__main__":
    main()
