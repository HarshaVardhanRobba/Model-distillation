# /// script
# requires-python = ">=3.12"
# dependencies = ["trl[vllm]==1.20.0", "datasets", "huggingface_hub", "peft"]
# ///
"""Stage 2: on-policy distillation (5.3). The student writes its own reports, the teacher scores every token, and the
loss pulls the student's next-token distribution toward the teacher's (generalized JSD; beta 1.0 is reverse KL).

Prompt-only data. The teacher (Qwen3-8B) is loaded next to the student during training.
"""

import argparse

from datasets import load_dataset
from trl import DistillationConfig, DistillationTrainer

p = argparse.ArgumentParser()
p.add_argument("--student", required=True, help="Hub id or path: Qwen/Qwen3-1.7B for S2, the S1 repo for S3")
p.add_argument("--teacher", default="Qwen/Qwen3-8B")
p.add_argument("--data", default="harsha-2025/writer-distill-prompts")
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=1e-6)
p.add_argument("--beta", type=float, default=1.0)
p.add_argument("--max_completion_length", type=int, default=2048)
p.add_argument("--max_model_len", type=int, default=12048, help="prompt + completion, for the colocated vLLM engine")
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--vllm_mem", type=float, default=0.3, help="GPU share for the colocated student vLLM engine")
p.add_argument("--save_steps", type=int, default=20)
p.add_argument("--no_push", action="store_true", help="pilot runs: skip the Hub push")
a = p.parse_args()

ds = load_dataset(a.data, split="train").select_columns(["prompt"])
print(f"{len(ds)} prompts, student {a.student}, teacher {a.teacher}, lr {a.lr}, beta {a.beta}, "
      f"max_completion_length {a.max_completion_length}")

args = DistillationConfig(
    output_dir="out",
    learning_rate=a.lr,
    beta=a.beta,
    temperature=1.0,
    max_completion_length=a.max_completion_length,  # the default of 512 would cut the JSON before it closes
    chat_template_kwargs={"enable_thinking": False},  # same prefix as inference (see notes/template_check.md)
    teacher_model_init_kwargs={"dtype": "bfloat16"},
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=a.vllm_mem,
    vllm_max_model_length=a.max_model_len,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=a.accum,
    num_train_epochs=a.epochs,
    max_steps=a.max_steps,
    bf16=True,
    logging_steps=1,
    save_steps=a.save_steps,
    save_total_limit=3,
    report_to="none",
    push_to_hub=not a.no_push,
    hub_model_id=None if a.no_push else a.out,
    hub_private_repo=True,
    hub_strategy="end",  # per-checkpoint pushes also store optimizer state and hit the private storage limit
)
trainer = DistillationTrainer(model=a.student, teacher_model=a.teacher, args=args, train_dataset=ds)
trainer.train()
if not a.no_push:
    import torch

    trainer.model.to(torch.bfloat16)  # 3.4 GB on the Hub instead of 6.9 GB in fp32
    trainer.push_to_hub()
