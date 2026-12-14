#!/usr/bin/env python3
"""
Run a model (base, or base + LoRA adapter) over the held-out eval set and
produce a predictions.jsonl that scripts/score_predictions.py can score.

Run on a GPU (Kaggle):
    # Baseline (no adapter):
    !python scripts/generate_predictions.py --base-model Qwen/Qwen2.5-7B-Instruct \
        --tools schemas/tools.json --eval-file data/processed/eval_holdout.jsonl \
        --out results/predictions_baseline.jsonl

    # Fine-tuned (with adapter):
    !python scripts/generate_predictions.py --base-model Qwen/Qwen2.5-7B-Instruct \
        --adapter outputs/qwen2.5-7b-tool-calling-lora \
        --tools schemas/tools.json --eval-file data/processed/eval_holdout.jsonl \
        --out results/predictions_finetuned.jsonl

NOT YET RUN END-TO-END (see train.py's docstring for why). The one piece of
this script that doesn't need a GPU or model at all -- parse_tool_calls(),
which turns the model's raw generated text into the structured
predicted_tool_calls format -- IS unit-tested; see tests/test_parse_tool_calls.py.
If generation looks fine but scoring looks wrong, that parser is the first
place to check: print the raw_output field this script saves alongside each
prediction and compare it by eye to what parse_tool_calls extracted.
"""

import argparse
import json
import re

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(raw_text: str) -> list:
    """
    Extract structured tool calls from a model's raw generated text.

    Qwen-style (and most Hermes-function-calling-derived) models emit tool
    calls as one or more:
        <tool_call>
        {"name": "...", "arguments": {...}}
        </tool_call>
    blocks. Plain text with no such blocks means "no tool call" -- this is
    intentional: a category-no_tool_needed response might say anything in
    plain prose, and that's fine, it just shouldn't contain a <tool_call> block.

    Malformed JSON inside a <tool_call> block is skipped (not crashed on) --
    a real malformed-JSON output from the model is itself a legitimate
    failure the eval should be able to surface via schema_validity_rate, not
    something this parser should mask by crashing or silently guessing.
    """
    calls = []
    for match in TOOL_CALL_PATTERN.finditer(raw_text):
        blob = match.group(1)
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        name = parsed.get("name")
        arguments = parsed.get("arguments", {})
        if name is not None and isinstance(arguments, dict):
            calls.append({"name": name, "arguments": arguments})
    return calls


def load_tools_for_chat_template(path: str) -> list:
    with open(path) as f:
        tools = json.load(f)
    converted = []
    for tool in tools:
        converted.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        })
    return converted


def main():
    parser = argparse.ArgumentParser(description="Generate predictions over the held-out eval set.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", default=None, help="Path or HF Hub id of a LoRA adapter; omit for baseline")
    parser.add_argument("--tools", default="schemas/tools.json")
    parser.add_argument("--eval-file", default="data/processed/eval_holdout.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    # Imports deferred to here so --help and unit tests of parse_tool_calls()
    # don't require torch/transformers/peft to be installed at all.
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tools = load_tools_for_chat_template(args.tools)

    print(f"Loading tokenizer + base model {args.base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit quantization, matching train.py's config -- NOT loading the base
    # model in full fp16 here: a 7B model in fp16 is ~14GB, which alone eats
    # almost all of a T4's 14.56GB VRAM, leaving no headroom for the LoRA
    # adapter or generation activations (this crashed with a CUDA OOM before
    # this fix was added). It's also the methodologically correct choice
    # regardless of memory: the adapter was trained (QLoRA) against a 4-bit
    # quantized base, so evaluating it against that same quantization is the
    # fair comparison -- not just a memory workaround.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # float16, not bfloat16: see lora_config.yaml's comment on T4
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        # Pinned to a single GPU, not "auto": on a multi-GPU box (Kaggle's
        # free T4 x2), "auto" can decide to offload some layers to CPU
        # (meta device), which makes LoRA adapter injection extremely slow.
        # Also see train.py's device_map comment for the DataParallel angle.
        device_map={"": 0},
        quantization_config=bnb_config,
    )
    if args.adapter:
        print(f"Loading LoRA adapter from {args.adapter} ...")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    eval_examples = []
    with open(args.eval_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            eval_examples.append(json.loads(line))

    n = len(eval_examples)
    with open(args.out, "w") as out_f:
        for i, example in enumerate(eval_examples):
            user_message = [example["messages"][0]]  # user turn only
            prompt = tokenizer.apply_chat_template(
                user_message, tools=tools, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,  # greedy, for reproducibility
                )
            generated = output_ids[0][inputs["input_ids"].shape[1]:]
            raw_text = tokenizer.decode(generated, skip_special_tokens=True)

            predicted_calls = parse_tool_calls(raw_text)
            out_f.write(json.dumps({
                "id": example["id"],
                "predicted_tool_calls": predicted_calls,
                "raw_output": raw_text,
            }) + "\n")

            if (i + 1) % 10 == 0 or (i + 1) == n:
                print(f"  {i + 1}/{n} done")

    print(f"Wrote predictions to {args.out}")


if __name__ == "__main__":
    main()
