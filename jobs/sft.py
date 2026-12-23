# /// script
# requires-python = ">=3.12"
# dependencies = ["trl==1.20.0", "datasets", "huggingface_hub", "peft"]
# ///
"""Stage 1: supervised fine-tuning of the student on the teacher's raw JSON outputs

Data is conversational prompt-completion, so TRL computes the loss on the completion only.
Full fine-tune on one A100 80 GB; pass --lora if it runs out of memory.
"""

import argparse

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="Hub dataset with prompt/completion columns")
p.add_argument("--student", default="Qwen/Qwen3-1.7B")
p.add_argument("--out", required=True, help="Hub model repo to push to")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--max_length", type=int, required=True, help="MAX_PROMPT_TOKENS + MAX_REPORT_TOKENS (12048)")
p.add_argument("--max_steps", type=int, default=-1, help="set to cap a pilot run; -1 means use epochs")
p.add_argument("--limit", type=int, default=0, help="train on the first N examples only (data-size curve)")
p.add_argument("--accum", type=int, default=4, help="runbook used 32 for ~600 examples; with 68 that gives only 4 steps")
p.add_argument("--lora", action="store_true", help="LoRA instead of a full fine-tune (use LR around 1e-4)")
a = p.parse_args()

ds = load_dataset(a.data, split="train")
if a.limit:
    ds = ds.select(range(min(a.limit, len(ds))))
print(f"{len(ds)} training examples, max_length {a.max_length}, lr {a.lr}, epochs {a.epochs}")

peft_config = None
if a.lora:
    from peft import LoraConfig

    peft_config = LoraConfig(r=64, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")

args = SFTConfig(
    output_dir="out",
    learning_rate=a.lr,
    num_train_epochs=a.epochs,
    max_steps=a.max_steps,
    max_length=a.max_length,  # the default of 1024 would cut every registry
    per_device_train_batch_size=1,
    gradient_accumulation_steps=a.accum,
    gradient_checkpointing=True,
    bf16=True,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,  # a float below 1 is a ratio of total steps (warmup_ratio was removed)
    logging_steps=1,
    save_steps=50,
    save_total_limit=2,
    report_to="none",
    push_to_hub=True,
    hub_model_id=a.out,
    hub_private_repo=True,
    hub_strategy="every_save",
)
trainer = SFTTrainer(model=a.student, args=args, train_dataset=ds, peft_config=peft_config)
trainer.train()
trainer.push_to_hub()
