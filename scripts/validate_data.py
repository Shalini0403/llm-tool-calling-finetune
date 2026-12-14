#!/usr/bin/env python3
"""
Validate synthetic tool-calling training data.

Usage:
    python3 validate_data.py --data-dir data/raw --schema schemas/tools.json

Checks:
  1. JSON parse integrity (every line parses)
  2. Top-level schema shape (exactly the 5 expected fields)
  3. Category validity (one of the 5 defined categories)
  4. Tool-call correctness against schemas/tools.json (tool exists, required args present)
  5. Category-logic consistency (e.g. no_tool_needed must have empty expected_tool_calls)
  6. ID uniqueness across all files
  7. Exact duplicate queries across the whole dataset
  8. Near-duplicate queries (fuzzy match, catches paraphrased repeats)
  9. Summary report with per-file and total category counts

Exits with code 1 if any hard errors are found (parse errors, bad schema shape,
unknown tool names, missing required args, duplicate IDs). Near-duplicates and
exact duplicate queries are reported as warnings (non-fatal) since some overlap
across categories may be intentional -- review them manually.
"""

import argparse
import difflib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VALID_CATEGORIES = {
    "correct_single_tool",
    "no_tool_needed",
    "hallucination_trap",
    "ambiguous_needs_clarification",
    "multi_tool_needed",
}

REQUIRED_TOP_LEVEL_FIELDS = {"id", "query", "category", "expected_tool_calls", "notes"}

# Categories whose expected_tool_calls must be an empty list.
ZERO_CALL_CATEGORIES = {"no_tool_needed", "hallucination_trap", "ambiguous_needs_clarification"}

NEAR_DUP_THRESHOLD = 0.90  # difflib ratio above this is flagged as a near-duplicate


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


def validate_file(filepath: Path, tool_schemas: dict, errors: list, warnings: list,
                   all_ids: dict, all_queries: dict, category_counts: Counter):
    local_count = 0
    with open(filepath) as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            loc = f"{filepath.name}:{lineno}"

            # 1. Parse integrity
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"[{loc}] JSON parse error: {e}")
                continue

            # 2. Schema shape
            fields = set(obj.keys())
            if fields != REQUIRED_TOP_LEVEL_FIELDS:
                missing = REQUIRED_TOP_LEVEL_FIELDS - fields
                extra = fields - REQUIRED_TOP_LEVEL_FIELDS
                if missing:
                    errors.append(f"[{loc}] missing fields: {sorted(missing)}")
                if extra:
                    errors.append(f"[{loc}] unexpected extra fields: {sorted(extra)}")
                continue

            ex_id = obj["id"]
            query = obj["query"]
            category = obj["category"]
            calls = obj["expected_tool_calls"]

            # 3. Category validity
            if category not in VALID_CATEGORIES:
                errors.append(f"[{loc}] id={ex_id}: invalid category '{category}'")
                continue
            category_counts[category] += 1
            local_count += 1

            # 6. ID uniqueness
            if ex_id in all_ids:
                errors.append(f"[{loc}] id={ex_id}: duplicate ID, also seen in {all_ids[ex_id]}")
            else:
                all_ids[ex_id] = loc

            # 5. Category-logic consistency
            if category in ZERO_CALL_CATEGORIES:
                if calls:
                    errors.append(f"[{loc}] id={ex_id}: category '{category}' must have empty "
                                   f"expected_tool_calls, found {len(calls)} call(s)")
            elif category == "correct_single_tool":
                if len(calls) != 1:
                    errors.append(f"[{loc}] id={ex_id}: category 'correct_single_tool' must have "
                                   f"exactly 1 call, found {len(calls)}")
            elif category == "multi_tool_needed":
                if len(calls) < 1:
                    errors.append(f"[{loc}] id={ex_id}: category 'multi_tool_needed' must have "
                                   f"at least 1 call, found {len(calls)}")

            # 4. Tool-call correctness against tools.json
            if not isinstance(calls, list):
                errors.append(f"[{loc}] id={ex_id}: expected_tool_calls is not a list")
            else:
                for call in calls:
                    if not isinstance(call, dict) or "name" not in call or "arguments" not in call:
                        errors.append(f"[{loc}] id={ex_id}: malformed tool call object {call}")
                        continue
                    name = call["name"]
                    args = call["arguments"]
                    if name not in tool_schemas:
                        errors.append(f"[{loc}] id={ex_id}: unknown tool name '{name}'")
                        continue
                    required = tool_schemas[name]["required"]
                    properties = tool_schemas[name]["properties"]
                    missing_args = required - set(args.keys())
                    unknown_args = set(args.keys()) - properties
                    if missing_args:
                        errors.append(f"[{loc}] id={ex_id}: tool '{name}' missing required "
                                       f"args: {sorted(missing_args)}")
                    if unknown_args:
                        errors.append(f"[{loc}] id={ex_id}: tool '{name}' has args not in "
                                       f"schema: {sorted(unknown_args)}")

            # 7. Exact duplicate queries (collected, reported after all files scanned)
            all_queries.setdefault(query, []).append((loc, ex_id))

    return local_count


def find_near_duplicates(all_queries: dict, threshold: float):
    """O(n^2) fuzzy match -- fine for a few thousand examples, not for huge corpora."""
    queries = list(all_queries.keys())
    near_dups = []
    for i in range(len(queries)):
        for j in range(i + 1, len(queries)):
            q1, q2 = queries[i], queries[j]
            if q1 == q2:
                continue  # handled as exact duplicates separately
            ratio = difflib.SequenceMatcher(None, q1.lower(), q2.lower()).ratio()
            if ratio >= threshold:
                near_dups.append((ratio, q1, q2, all_queries[q1], all_queries[q2]))
    near_dups.sort(reverse=True)
    return near_dups


def main():
    parser = argparse.ArgumentParser(description="Validate synthetic tool-calling training data.")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing .jsonl files")
    parser.add_argument("--schema", default="schemas/tools.json", help="Path to tools.json")
    parser.add_argument("--report", default="results/validation_report.txt",
                         help="Where to write the summary report")
    parser.add_argument("--skip-near-dup", action="store_true",
                         help="Skip the O(n^2) near-duplicate check (useful for very large datasets)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    schema_path = Path(args.schema)
    report_path = Path(args.report)

    if not schema_path.exists():
        print(f"ERROR: schema file not found: {schema_path}", file=sys.stderr)
        sys.exit(1)
    if not data_dir.exists():
        print(f"ERROR: data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    tool_schemas = load_tool_schemas(schema_path)

    jsonl_files = sorted(data_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"ERROR: no .jsonl files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    errors = []
    warnings = []
    all_ids = {}
    all_queries = {}
    per_file_counts = {}
    grand_counts = Counter()
    total_examples = 0

    for fp in jsonl_files:
        cat_counts_before = Counter()
        n = validate_file(fp, tool_schemas, errors, warnings, all_ids, all_queries, cat_counts_before)
        per_file_counts[fp.name] = cat_counts_before
        grand_counts.update(cat_counts_before)
        total_examples += n

    # Exact duplicate queries
    exact_dups = {q: locs for q, locs in all_queries.items() if len(locs) > 1}

    # Near-duplicate queries (fuzzy)
    near_dups = []
    if not args.skip_near_dup:
        near_dups = find_near_duplicates(all_queries, NEAR_DUP_THRESHOLD)

    # --- Build report ---
    lines = []
    lines.append("=" * 70)
    lines.append("DATA VALIDATION REPORT")
    lines.append("=" * 70)
    lines.append(f"Files scanned: {len(jsonl_files)}")
    for fp in jsonl_files:
        counts = per_file_counts[fp.name]
        lines.append(f"  {fp.name}: {sum(counts.values())} examples -> {dict(counts)}")
    lines.append(f"\nTotal examples: {total_examples}")
    lines.append(f"Category totals: {dict(grand_counts)}")
    lines.append(f"Unique IDs: {len(all_ids)}")
    lines.append(f"Unique queries: {len(all_queries)}")

    lines.append(f"\n--- HARD ERRORS: {len(errors)} ---")
    if errors:
        for e in errors[:200]:
            lines.append(f"  ERROR: {e}")
        if len(errors) > 200:
            lines.append(f"  ... and {len(errors) - 200} more errors (truncated)")
    else:
        lines.append("  None.")

    lines.append(f"\n--- EXACT DUPLICATE QUERIES: {len(exact_dups)} ---")
    if exact_dups:
        for q, locs in list(exact_dups.items())[:100]:
            lines.append(f"  DUP: \"{q}\" -> {locs}")
        if len(exact_dups) > 100:
            lines.append(f"  ... and {len(exact_dups) - 100} more (truncated)")
    else:
        lines.append("  None.")

    lines.append(f"\n--- NEAR-DUPLICATE QUERIES (ratio >= {NEAR_DUP_THRESHOLD}): {len(near_dups)} ---")
    if near_dups:
        for ratio, q1, q2, locs1, locs2 in near_dups[:100]:
            lines.append(f"  NEAR-DUP ({ratio:.2f}): \"{q1}\" [{locs1}]")
            lines.append(f"              vs       \"{q2}\" [{locs2}]")
        if len(near_dups) > 100:
            lines.append(f"  ... and {len(near_dups) - 100} more (truncated)")
    else:
        lines.append("  None." if not args.skip_near_dup else "  Skipped (--skip-near-dup).")

    lines.append("\n" + "=" * 70)
    if errors:
        lines.append(f"RESULT: FAILED -- {len(errors)} hard error(s) must be fixed before training.")
    else:
        lines.append("RESULT: PASSED -- no hard errors. Review duplicate warnings above.")
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    print(report_text)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report_text + "\n")
    print(f"\nFull report written to {report_path}")

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
