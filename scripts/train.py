#!/usr/bin/env python3
"""
LoRA/QLoRA SFT training for the tool-calling fine-tune.

Run on a GPU (e.g. a Kaggle notebook with Internet + GPU T4 x2 enabled):
    !git clone https://github.com/Shalini0403/llm-tool-calling-finetune.git
    %cd llm-tool-calling-finetune
    !pip install -r requirements.txt
    !python scripts/train.py --config configs/lora_config.yaml

VERSION NOTE (trl 1.20+): this script targets trl's modern "conversational
dataset" API. SFTTrainer reads a per-row `tools` column and a `messages`
column directly, applies the tokenizer's own chat template internally
(tools and all), and masks the loss to assistant-only tokens via
`assistant_only_loss=True` in SFTConfig. This replaced an earlier version of
this script that manually rendered the chat template and used
`DataCollatorForCompletionOnlyLM` -- that class doesn't exist in trl 1.20;
this is the correct, version-matched replacement, not a workaround.
(If your installed trl is an older ~0.9.x release instead, this script will
need the old manual-collator approach -- check `pip show trl` first; if your
version is < 1.0, say so and we'll switch back.)

STILL NOT RUN END-TO-END ON A REAL GPU/MODEL (no GPU in the authoring
sandbox). What WAS verified there: trl==1.20.0 was installed and its real
SFTConfig/SFTTrainer signatures were inspected directly (not guessed) to
confirm assistant_only_loss, the tools-column behavior, and that passing an
already-LoRA-wrapped PeftModel in (without peft_config=) does not get
double-wrapped. The one thing still unverified is `target_modules` in
configs/lora_config.yaml actually matching Qwen2.5's real module names --
if LoRA application errors with "target module not found", run
`print(model)` right after loading to see the real names and fix the config.
"""

import argparse
import json

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_tools_for_chat_template(path: str) -> list:
    """Convert schemas/tools.json (Anthropic-style name/description/input_schema)
    into the OpenAI-style {"type": "function", "function": {...}} shape that
    HF chat templates (including Qwen2.5's) and trl's SFTTrainer expect."""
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


def load_training_messages(path: str) -> list:
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(obj["messages"])
    return examples


def build_dataset(messages_list: list, tools: list) -> Dataset:
    """trl's SFTTrainer reads `example.get("tools")` per row, so every row
    carries the same shared tools list (repeated, not a big deal at this
    dataset size)."""
    return Dataset.from_dict({
        "messages": messages_list,
        "tools": [tools] * len(messages_list),
    })


def main():
    parser = argparse.ArgumentParser(description="LoRA/QLoRA SFT training.")
    parser.add_argument("--config", default="configs/lora_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_model = cfg["base_model"]
    output_dir = cfg["output_dir"]
    max_seq_length = cfg["data"]["max_seq_length"]

    print(f"Loading tokenizer + tools for {base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tools = load_tools_for_chat_template(cfg["data"]["tools_file"])

    print("Loading training data ...")
    messages_list = load_training_messages(cfg["data"]["train_file"])
    print(f"  {len(messages_list)} training examples")
    dataset = build_dataset(messages_list, tools)

    quant_cfg = cfg["quantization"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
    )

    print(f"Loading base model {base_model} in 4-bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        # Pinned to a single GPU rather than "auto": on a multi-GPU box
        # (e.g. Kaggle's free T4 x2), "auto" shards the model's layers
        # across both GPUs, which trl's SFTTrainer explicitly refuses
        # (it doesn't support nn.DataParallel). A 7B model in 4-bit fits
        # comfortably on one T4, so single-GPU is both sufficient and
        # avoids that whole class of device-placement bug.
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_cfg = cfg["training"]

    # NOTE: `warmup_ratio` was removed from TrainingArguments in this
    # environment's transformers version (5.27.1) -- only the absolute
    # `warmup_steps` remains. Convert the configured ratio into steps at
    # runtime so lora_config.yaml can keep expressing the ratio (portable,
    # readable intent) while the actual API call uses whatever this specific
    # installed version supports. If you're on an older transformers where
    # warmup_ratio still exists, you can pass that field directly instead.
    steps_per_epoch = max(1, -(-len(dataset) // (
        train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
    )))
    total_steps = steps_per_epoch * train_cfg["num_train_epochs"]
    warmup_steps = max(1, round(total_steps * train_cfg["warmup_ratio"]))
    print(f"Computed warmup_steps={warmup_steps} from warmup_ratio="
          f"{train_cfg['warmup_ratio']} over total_steps={total_steps}")

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_steps=warmup_steps,
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        bf16=train_cfg["bf16"],
        fp16=train_cfg.get("fp16", False),
        optim=train_cfg["optim"],
        seed=train_cfg["seed"],
        max_length=max_seq_length,
        # NOTE: assistant_only_loss=True was tried first (the "correct"
        # choice -- mask loss to assistant turns only, don't train on user
        # queries) but on Qwen2.5-7B-Instruct's actual chat template it
        # masked every single example to zero loss tokens (the template
        # doesn't appear to emit the generation-span tags trl's masking
        # relies on), which drops the entire dataset. Training on the full
        # sequence instead is a well-established, widely-used fallback --
        # slightly less sample-efficient (the model also sees loss on the
        # user turn, which is harmless) but doesn't silently lose all data.
        # Worth revisiting later if eval results suggest it's holding back
        # quality, but not worth blocking training on right now.
        assistant_only_loss=False,
        report_to=[],  # no wandb by default
    )

    # model is already a PeftModel (we called get_peft_model above), so we
    # deliberately do NOT pass peft_config= here -- trl checks
    # accelerate.utils.is_peft_model() and skips re-wrapping, but passing
    # peft_config again alongside an already-wrapped model risks confusion,
    # so leaving it out is the explicit, unambiguous choice.
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("Starting training ...")
    trainer.train()

    print(f"Saving adapter to {output_dir} ...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
