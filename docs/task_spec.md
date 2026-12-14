# Task Specification: Fine-tuning for Reliable Tool-Calling

## Problem statement
Base instruction-tuned models frequently make mistakes when selecting and
calling tools: they pick the wrong tool, emit JSON that doesn't match the
schema, invent parameters that don't exist, or call a tool when none is
needed. This project fine-tunes a small open model (LoRA/QLoRA) to reduce
these specific failure modes, measured against a held-out test set never
seen during training.

## Target failure modes
1. **Wrong tool selection** — model calls a tool other than the correct one
   for the user's request, or fails to call any tool when one is needed.
2. **Schema violations** — the emitted JSON does not validate against the
   tool's JSON Schema (missing required fields, wrong types, malformed JSON).
3. **Hallucinated parameters** — the model invents argument values or
   entire fields not present in the schema or not inferable from the query.

(Secondary, tracked but not a primary target: missed multi-tool calls when
a query genuinely requires more than one tool.)

## Success criteria (held-out test set)
| Metric | Baseline (expected) | Target after fine-tuning |
|---|---|---|
| Schema-validity rate | measure first | ≥ 95% |
| Tool-name exact-match rate | measure first | ≥ 90% |
| Hallucinated-field rate | measure first | ≤ 3% |
| False-positive tool-call rate (calls a tool when none needed) | measure first | ≤ 5% |

## Scope
- Base model: TBD (Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct)
- Method: LoRA / QLoRA supervised fine-tuning
- Data: synthetic, generated via Claude, covering 10 tool schemas
  (see `schemas/tools.json`)
- Out of scope: multi-turn tool-use chains, RL-based methods (DPO is a
  possible stretch goal, not required for v1)
