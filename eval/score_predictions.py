#!/usr/bin/env python3
"""
Score a model's predictions against the held-out eval set, computing the
4 metrics defined in docs/task_spec.md.

DESIGN: this script is model-agnostic on purpose. It does not load or run
any model itself -- it just compares a predictions file against ground
truth. This keeps the scoring logic testable right now, with zero GPU/model
involved, and keeps "run the model" and "score the output" as separate,
independently-debuggable steps.

Ground truth format (data/processed/eval_holdout.jsonl, one line per example):
  {"id": "ex_0001", "category": "correct_single_tool",
   "messages": [{"role": "user", "content": "..."},
                {"role": "assistant", "content": null or str,
                 "tool_calls": [{"type": "function", "function": {"name": ..., "arguments": {...}}}]}]}

Predictions format (one line per eval example, same ids):
  {"id": "ex_0001", "predicted_tool_calls": [{"name": "...", "arguments": {...}}, ...]}
(predicted_tool_calls == [] means the model chose not to call any tool)

Usage:
    python3 score_predictions.py \
        --ground-truth data/processed/eval_holdout.jsonl \
        --predictions results/predictions_baseline.jsonl \
        --schema schemas/tools.json \
        --label baseline_qwen25_7b_instruct
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ZERO_CALL_CATEGORIES = {"no_tool_needed", "hallucination_trap", "ambiguous_needs_clarification"}
TOOL_CALL_CATEGORIES = {"correct_single_tool", "multi_tool_needed"}


def load_tool_schemas(schema_path: Path):
    with open(schema_path) as f:
        tools = json.load(f)
    by_name = {}
    for tool in tools:
        name = tool["name"]
        required = set(tool.get("input_schema", {}).get("required", []))
        properties = set(tool.get("input_schema", {}).get("properties", {}).keys())
        by_name[name] = {"required": required, "properties": properties}
    return by_name


def load_ground_truth(path: Path):
    """Return {id: {"category": ..., "expected_calls": [{"name":.., "arguments":{..}}]}}."""
    gt = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            assistant = obj["messages"][1]
            expected_calls = [
                {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in assistant.get("tool_calls", [])
            ]
            gt[obj["id"]] = {"category": obj["category"], "expected_calls": expected_calls}
    return gt


def load_predictions(path: Path):
    preds = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            preds[obj["id"]] = obj.get("predicted_tool_calls", [])
    return preds


def is_schema_valid_call(call: dict, tool_schemas: dict):
    """Returns (is_valid, reason_if_invalid)."""
    name = call.get("name")
    args = call.get("arguments", {})
    if name not in tool_schemas:
        return False, f"unknown tool '{name}'"
    schema = tool_schemas[name]
    missing = schema["required"] - set(args.keys())
    unknown = set(args.keys()) - schema["properties"]
    if missing:
        return False, f"missing required args {sorted(missing)}"
    if unknown:
        return False, f"unknown args {sorted(unknown)}"
    return True, None


def score(ground_truth: dict, predictions: dict, tool_schemas: dict):
    missing_ids = set(ground_truth) - set(predictions)
    extra_ids = set(predictions) - set(ground_truth)

    # --- Metric 1: schema validity rate (call-level) ---
    total_calls = 0
    valid_calls = 0
    schema_violations = []

    # --- Metric 2: tool-name exact-match rate ---
    tool_match_total = 0
    tool_match_correct = 0
    tool_match_failures = []

    # --- Metric 3: hallucinated-field rate ---
    total_predicted_fields = 0
    hallucinated_fields = 0
    hallucination_examples = []

    # --- Metric 4: false-positive tool-call rate ---
    fp_total = 0
    fp_count = 0
    fp_examples = []

    # Bonus diagnostic: false negatives (model failed to call when expected)
    fn_total = 0
    fn_count = 0

    for ex_id, gt in ground_truth.items():
        if ex_id not in predictions:
            continue
        category = gt["category"]
        expected_calls = gt["expected_calls"]
        predicted_calls = predictions[ex_id]

        # Metric 1: schema validity, call-level, over every predicted call regardless of category
        for call in predicted_calls:
            total_calls += 1
            ok, reason = is_schema_valid_call(call, tool_schemas)
            if ok:
                valid_calls += 1
            else:
                schema_violations.append((ex_id, call.get("name"), reason))

        if category in TOOL_CALL_CATEGORIES:
            # Metric 2: tool-name exact-match (set-based, order independent)
            tool_match_total += 1
            expected_names = sorted(c["name"] for c in expected_calls)
            predicted_names = sorted(c["name"] for c in predicted_calls)
            if expected_names == predicted_names:
                tool_match_correct += 1
            else:
                tool_match_failures.append((ex_id, expected_names, predicted_names))

            # Bonus: false negative -- model predicted fewer calls than expected
            if expected_calls and not predicted_calls:
                fn_total += 1
                fn_count += 1
            elif expected_calls:
                fn_total += 1

            # Metric 3: hallucinated-field rate, matched by tool name
            expected_by_name = {c["name"]: c["arguments"] for c in expected_calls}
            for call in predicted_calls:
                name = call.get("name")
                args = call.get("arguments", {})
                total_predicted_fields += len(args)
                if name not in expected_by_name:
                    # entire call unmatched -- every field counts as hallucinated
                    hallucinated_fields += len(args)
                    if args:
                        hallucination_examples.append((ex_id, name, list(args.keys()), "unmatched tool call"))
                    continue
                expected_args = expected_by_name[name]
                bad_fields = [k for k in args if k not in expected_args]
                hallucinated_fields += len(bad_fields)
                if bad_fields:
                    hallucination_examples.append((ex_id, name, bad_fields, "field(s) not in expected call"))

        elif category in ZERO_CALL_CATEGORIES:
            # Metric 4: false-positive tool-call rate
            fp_total += 1
            if predicted_calls:
                fp_count += 1
                fp_examples.append((ex_id, category, [c.get("name") for c in predicted_calls]))

    def pct(num, den):
        return round(100.0 * num / den, 2) if den else None

    results = {
        "n_ground_truth": len(ground_truth),
        "n_predictions": len(predictions),
        "n_missing_predictions": len(missing_ids),
        "n_extra_predictions": len(extra_ids),
        "schema_validity_rate_pct": pct(valid_calls, total_calls),
        "schema_validity_calls_checked": total_calls,
        "tool_name_exact_match_rate_pct": pct(tool_match_correct, tool_match_total),
        "tool_name_examples_checked": tool_match_total,
        "hallucinated_field_rate_pct": pct(hallucinated_fields, total_predicted_fields),
        "hallucinated_fields_checked": total_predicted_fields,
        "false_positive_tool_call_rate_pct": pct(fp_count, fp_total),
        "false_positive_examples_checked": fp_total,
        "false_negative_rate_pct_BONUS": pct(fn_count, fn_total),
    }
    details = {
        "missing_ids": sorted(missing_ids),
        "extra_ids": sorted(extra_ids),
        "schema_violations": schema_violations,
        "tool_match_failures": tool_match_failures,
        "hallucination_examples": hallucination_examples,
        "false_positive_examples": fp_examples,
    }
    return results, details


def main():
    parser = argparse.ArgumentParser(description="Score predictions against the held-out eval set.")
    parser.add_argument("--ground-truth", default="data/processed/eval_holdout.jsonl")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--schema", default="schemas/tools.json")
    parser.add_argument("--label", default="run")
    parser.add_argument("--report-dir", default="results")
    args = parser.parse_args()

    tool_schemas = load_tool_schemas(Path(args.schema))
    ground_truth = load_ground_truth(Path(args.ground_truth))
    predictions = load_predictions(Path(args.predictions))

    results, details = score(ground_truth, predictions, tool_schemas)

    lines = []
    lines.append("=" * 70)
    lines.append(f"EVAL REPORT: {args.label}")
    lines.append("=" * 70)
    for k, v in results.items():
        lines.append(f"{k}: {v}")

    lines.append("\n--- Schema violations (first 20) ---")
    for ex_id, name, reason in details["schema_violations"][:20]:
        lines.append(f"  {ex_id}: tool='{name}' -> {reason}")
    if not details["schema_violations"]:
        lines.append("  None.")

    lines.append("\n--- Tool-name match failures (first 20) ---")
    for ex_id, expected, predicted in details["tool_match_failures"][:20]:
        lines.append(f"  {ex_id}: expected {expected}, predicted {predicted}")
    if not details["tool_match_failures"]:
        lines.append("  None.")

    lines.append("\n--- Hallucinated fields (first 20) ---")
    for ex_id, name, fields, reason in details["hallucination_examples"][:20]:
        lines.append(f"  {ex_id}: tool='{name}' fields={fields} ({reason})")
    if not details["hallucination_examples"]:
        lines.append("  None.")

    lines.append("\n--- False positives: tool called when none expected (first 20) ---")
    for ex_id, category, names in details["false_positive_examples"][:20]:
        lines.append(f"  {ex_id} ({category}): called {names}")
    if not details["false_positive_examples"]:
        lines.append("  None.")

    if details["missing_ids"]:
        lines.append(f"\nWARNING: {len(details['missing_ids'])} eval ids had no prediction: "
                      f"{details['missing_ids'][:10]}")

    report = "\n".join(lines)
    print(report)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"eval_report_{args.label}.txt"
    with open(out_path, "w") as f:
        f.write(report + "\n")
    print(f"\nFull report written to {out_path}")


if __name__ == "__main__":
    main()
