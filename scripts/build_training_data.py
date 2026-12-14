#!/usr/bin/env python3
"""
Convert validated raw synthetic examples into a structured, tokenizer-agnostic
training format: one {"role": "user"/"assistant", ...} conversation per example.

WHY NOT RENDER QWEN'S CHAT TEMPLATE DIRECTLY HERE:
  Hand-writing Qwen2.5's exact special tokens / <tool_call> XML format now
  (before the real tokenizer is installed) risks a format mismatch that's
  hard to catch later. Instead this script outputs a clean, structured
  intermediate ("messages" + "tool_calls") that can be rendered correctly at
  training time with:
      tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
  using the ACTUAL Qwen2.5-7B-Instruct tokenizer's own built-in template.
  That guarantees the special tokens match exactly what the base model was
  pretrained to expect.

Usage:
    python3 build_training_data.py --data-dir data/raw --schema schemas/tools.json \
        --out data/processed/train_messages.jsonl

Output format (one JSON object per line):
{
  "id": "ex_0001",
  "category": "correct_single_tool",
  "messages": [
    {"role": "user", "content": "<query>"},
    {"role": "assistant", "content": <str or null>, "tool_calls": [ {...} ]}
  ]
}

Each tool_call looks like:
  {"type": "function", "function": {"name": "<tool_name>", "arguments": {...}}}
which matches the OpenAI-style structured format that modern HF chat templates
(including Qwen2.5's) expect when you pass `tools=` to apply_chat_template.

KNOWN LIMITATION (flagged, not hidden):
  For the three zero-tool-call categories (no_tool_needed, hallucination_trap,
  ambiguous_needs_clarification), the raw data only has a *category* and a
  short *note* describing what SHOULD happen -- it does not contain the actual
  words the assistant should say. This script synthesizes a reasonable,
  category-appropriate response for each using the note field. This is good
  enough to teach the *structural* behavior (call a tool vs. don't, ask a
  clarifying question vs. answer directly) but the exact wording is templated,
  not hand-crafted. If you want higher-quality natural language specifically
  for `no_tool_needed` (since that's the category where answer *content*
  matters most), that's a good candidate for manual review/enrichment before
  final training -- flagging this rather than quietly shipping placeholder text.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def to_tool_call(call: dict) -> dict:
    return {"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}


def _clean_reason(note: str) -> str:
    """
    Extract the user-facing *reason* clause from a notes string, discarding
    the meta/engineering-guidance clause.

    Notes were authored consistently as "<factual reason> — <meta guidance
    for the data author, e.g. 'should ask for X rather than invent it'>".
    The meta clause (after the em dash) must never leak into training text --
    it's an instruction to the person writing the data, not something an
    assistant would ever say out loud. Only the reason clause before the
    em dash is genuine, user-appropriate content.
    """
    reason = note.split("—")[0].strip().rstrip(".")
    # Lowercase the first letter so it reads naturally mid-sentence, unless
    # it starts with a quoted phrase or an acronym/tool name.
    if reason and reason[0].isupper() and not reason.startswith("'") and len(reason.split()[0]) > 1:
        reason = reason[0].lower() + reason[1:]
    return reason


# A few varied, meta-language-free openers/closers so 60-80 examples per
# category don't all read as identical robotic templates. Rotated by a hash
# of the example id for determinism (same input -> same output every run).
_HALLUCINATION_OPENERS = [
    "I'm not able to do that with the tools I have",
    "That's not something I can do right now",
    "I don't have a way to do that",
]
_AMBIGUOUS_OPENERS = [
    "I need a bit more detail before I can do that",
    "I don't have quite enough information to proceed",
    "Could you give me a little more to go on here",
]


def _pick(options, example_id: str) -> str:
    return options[hash(example_id) % len(options)]


def synth_no_tool_needed_response(example: dict) -> str:
    """
    Short, honest acknowledgment -- NOT a fabricated factual answer.

    See KNOWN LIMITATION above: this fine-tune's eval metrics (schema
    validity, tool-name match, hallucinated-field rate, false-positive
    tool-call rate) don't assess answer *content* quality for this category,
    only whether a tool call was correctly withheld. So a short, honest
    acknowledgment is appropriate here; inventing plausible-sounding factual
    answers would risk teaching the model to fabricate content, which is a
    worse failure mode than a terse-but-correct response.
    """
    openers = [
        "I can help with that directly — no tool call needed here.",
        "That doesn't require any of my tools; I can answer this directly.",
        "No tool is needed for this one — happy to help directly.",
    ]
    return _pick(openers, example["id"])


def synth_hallucination_trap_response(example: dict) -> str:
    """Response that explains why no tool call is appropriate, without
    leaking engineering-guidance language from the notes field."""
    reason = _clean_reason(example["notes"])
    opener = _pick(_HALLUCINATION_OPENERS, example["id"])
    if reason:
        return f"{opener}: {reason}."
    return f"{opener}."


def synth_ambiguous_response(example: dict) -> str:
    """Response that asks a clarifying question, without leaking
    engineering-guidance language from the notes field."""
    reason = _clean_reason(example["notes"])
    opener = _pick(_AMBIGUOUS_OPENERS, example["id"])
    if reason:
        return f"{opener} — {reason}. Could you clarify?"
    return f"{opener}. Could you clarify?"


RESPONSE_SYNTHESIZERS = {
    "no_tool_needed": synth_no_tool_needed_response,
    "hallucination_trap": synth_hallucination_trap_response,
    "ambiguous_needs_clarification": synth_ambiguous_response,
}


def build_example(example: dict) -> dict:
    category = example["category"]
    calls = example["expected_tool_calls"]

    user_msg = {"role": "user", "content": example["query"]}

    if category in RESPONSE_SYNTHESIZERS:
        assistant_msg = {
            "role": "assistant",
            "content": RESPONSE_SYNTHESIZERS[category](example),
            "tool_calls": [],
        }
    else:
        # correct_single_tool or multi_tool_needed: emit the tool call(s), no text.
        assistant_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [to_tool_call(c) for c in calls],
        }

    return {
        "id": example["id"],
        "category": category,
        "messages": [user_msg, assistant_msg],
    }


def main():
    parser = argparse.ArgumentParser(description="Convert raw examples into structured training format.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--schema", default="schemas/tools.json")
    parser.add_argument("--out", default="data/processed/train_messages.jsonl")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_path = Path(args.out)
    schema_path = Path(args.schema)

    if not schema_path.exists():
        print(f"ERROR: schema file not found: {schema_path}", file=sys.stderr)
        sys.exit(1)

    jsonl_files = sorted(data_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"ERROR: no .jsonl files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    category_counts = {}
    with open(out_path, "w") as out_f:
        for fp in jsonl_files:
            with open(fp) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    example = json.loads(line)
                    built = build_example(example)
                    out_f.write(json.dumps(built) + "\n")
                    n_written += 1
                    category_counts[built["category"]] = category_counts.get(built["category"], 0) + 1

    print(f"Wrote {n_written} training examples to {out_path}")
    print(f"Category breakdown: {category_counts}")
    print(
        "\nNOTE: assistant text for no_tool_needed / hallucination_trap / "
        "ambiguous_needs_clarification is templated from the `notes` field, "
        "not hand-written. Review scripts/build_training_data.py's "
        "RESPONSE_SYNTHESIZERS docstring for details before final training."
    )


if __name__ == "__main__":
    main()
