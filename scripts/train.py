#!/usr/bin/env python3
"""
LoRA/QLoRA SFT training for the tool-calling fine-tune.

Run on a GPU (e.g. a Kaggle notebook with Internet + GPU T4 x2 enabled):
    !git clone https://github.com/Shalini0403/llm-tool-calling-finetune.git
    %cd llm-tool-calling-finetune
    !pip install -r requirements.txt
    !python scripts/train.py --config configs/lora_config.yaml

IMPORTANT -- NOT YET RUN END-TO-END:
This script was written and syntax-checked but could not be run against the
real base model or GPU in the authoring environment (no GPU, no network path
to Hugging Face Hub from that sandbox). The following are the parts most
likely to need a small fix once run for real -- if you hit an error, paste
the exact traceback back and it's a quick fix, same as we did with the git
auth issue earlier:
  1. `target_modules` in configs/lora_config.yaml -- these are the standard
     Qwen2 projection names, but if LoRA application errors with something
     like "target module not found", run `print(model)` right after loading
     to see the real module names and update the config.
  2. The trl SFTTrainer constructor signature varies a bit across trl
     versions (dataset_text_field/max_seq_length are passed directly here,
     matching trl ~0.9.x; newer trl versions move some of these into an
     SFTConfig object instead). If you get a TypeError on SFTTrainer(...),
     that's almost certainly a trl version mismatch -- paste the error.
  3. The response_template used to mask the loss onto assistant-only tokens
     is derived at RUNTIME from the tokenizer's own chat template (see
     derive_response_template below), specifically to avoid hardcoding
     Qwen's special tokens incorrectly. If this comes back empty/wrong,
     that function's printed debug output will show exactly what the
     template rendered, which tells us how to fix it.
"""

import argparse
import json
import os

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_tools_for_chat_template(path: str) -> list:
    """Convert schemas/tools.json (Anthropic-style name/description/input_schema)
    into the OpenAI-style {"type": "function", "function": {...}} shape that
    HF chat templates (including Qwen2.5's) expect via apply_chat_template(tools=...)."""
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


def derive_response_template(tokenizer, tools: list) -> str:
    """
    Figure out, at runtime, the literal text the chat template inserts right
    before the assistant's turn begins -- e.g. "<|im_start|>assistant\\n" for
    ChatML-style models like Qwen. We derive this by diffing the rendered
    template WITH a generation prompt against WITHOUT one, rather than
    hardcoding the special tokens, since guessing wrong here would silently
    make the loss-masking collator train on the wrong span.
    """
    dummy_messages = [{"role": "user", "content": "test"}]
    without_gen_prompt = tokenizer.apply_chat_template(
        dummy_messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    with_gen_prompt = tokenizer.apply_chat_template(
        dummy_messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    if not with_gen_prompt.startswith(without_gen_prompt):
        # Template structure wasn't a simple prefix relationship -- bail out
        # loudly rather than guess wrong.
        print("WARNING: could not cleanly derive response_template.")
        print(f"  without_gen_prompt tail: ...{without_gen_prompt[-80:]!r}")
        print(f"  with_gen_prompt tail:    ...{with_gen_prompt[-80:]!r}")
        raise RuntimeError(
            "derive_response_template: template is not a simple prefix extension. "
            "Inspect the two printed strings above and hardcode response_template manually."
        )
    marker = with_gen_prompt[len(without_gen_prompt):]
    print(f"Derived response_template: {marker!r}")
    return marker


def build_text_dataset(messages_list: list, tokenizer, tools: list) -> Dataset:
    texts = []
    for messages in messages_list:
        text = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False
        )
        texts.append(text)
    return Dataset.from_dict({"text": texts})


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
    dataset = build_text_dataset(messages_list, tokenizer, tools)
    print("Sample rendered example:\n", dataset[0]["text"][:500], "...\n")

    response_template = derive_response_template(tokenizer, tools)
    collator = DataCollatorForCompletionOnlyLM(response_template=response_template, tokenizer=tokenizer)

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
        device_map="auto",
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
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        bf16=train_cfg["bf16"],
        optim=train_cfg["optim"],
        seed=train_cfg["seed"],
        report_to=[],  # no wandb by default; add "wandb" here if you want tracking
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    print("Starting training ...")
    trainer.train()

    print(f"Saving adapter to {output_dir} ...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
