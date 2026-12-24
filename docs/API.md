[← Back to README](../README.md)

# API and code map

This project has no HTTP server. Its interfaces are the job scripts that run on Hugging Face Jobs, the local scripts,
a small Python package, and the Hub datasets that connect them.

## Python package: `model_distillation`

Installed by `uv sync` from `src/model_distillation/`.

| Function | Signature | Returns |
|---|---|---|
| `prompts.build_messages` | `build_messages(registry: str) -> list[dict]` | the chat messages the research assistant's Writer sends: system (`WRITER_SYSTEM_A` + `JSON_INSTRUCTION`), then the registry as the user message |
| `metrics.check` | `check(raw_text: str, registry: str, finish_reason: str \| None = None) -> dict` | code checks on one raw output (fields below) |
| `outputs.load_prompts` | `load_prompts(split: str) -> dict[str, dict]` | prompt rows of one split from `HUB_PROMPTS`, keyed by `id` |
| `outputs.load_outputs` | `load_outputs(model_id: str, split: str) -> list[dict]` | output rows of config `<model_id>_<split>` from `HUB_OUTPUTS` |
| `stats.boot_mean` | `boot_mean(x, n=2000, seed=0) -> (mean, lo, hi)` | mean and 95% bootstrap interval over items |
| `stats.boot_diff` | `boot_diff(a, b, n=2000, seed=0) -> (mean, lo, hi)` | paired difference `mean(a - b)` on the same items |
| `stats.boot_ratio` | `boot_ratio(student, teacher, n=2000, seed=0) -> (ratio, lo, hi)` | student mean over teacher mean, same items resampled for both |

### `check()` result

| Field | Meaning |
|---|---|
| `parse_ok` | the output parsed as one `ReportDraft` JSON object (a code fence or an empty think block is allowed) |
| `render_ok` | the research assistant's renderer accepted it |
| `invalid_ids` | cited ids that are not in the registry, counted before the renderer strips them |
| `total_ids` | all cited ids |
| `think_leak` | a `<think>` block contains text |
| `truncated` | `finish_reason == "length"` |
| `report` | the rendered report text, or `None` |

### Example

```python
from model_distillation.metrics import check
from model_distillation.outputs import load_outputs, load_prompts

prompts = load_prompts("test")
for row in load_outputs("S2", "test"):
    r = check(row["raw_text"], prompts[row["id"]]["registry"], row["finish_reason"])
    print(row["id"], r["render_ok"], r["invalid_ids"], r["total_ids"])
```

## Hugging Face Jobs scripts

Run with `hf jobs uv run --flavor a100-large --timeout <t> -s HF_TOKEN jobs/<script>.py -- <options>`. Each script
declares its own dependencies in its `# /// script` header.

### `jobs/generate.py`: generate outputs with vLLM

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | Hub id or path to generate with |
| `--model_id` | required | name for the rows and the config, e.g. `S2` |
| `--split` | `val` | `val`, `test`, `train`, or a comma list |
| `--samples` | 1 | outputs per prompt |
| `--temperature`, `--top_p` | 0.0, 1.0 | 0.0 is greedy |
| `--limit` | 0 | only N evenly spaced prompts per split (pilots) |
| `--tag` | empty | suffix for the config name, e.g. `_pilot` |
| `--max_tokens` | 2048 | report limit |
| `--max_prompt_tokens` | 10000 | prompt limit; `max_model_len` is the sum |
| `--prompts_repo`, `--out_repo` | `harsha-2025/writer-distill-prompts`, `harsha-2025/writer-distill-eval-outputs` | Hub datasets |

### `jobs/sft.py`: Stage 1

| Option | Default | Meaning |
|---|---|---|
| `--data` | required | Hub dataset with `prompt` and `completion` columns |
| `--student` | `Qwen/Qwen3-1.7B` | starting model |
| `--out` | required | Hub model repo to push to |
| `--lr` | 1e-5 | S1 used 2e-5 |
| `--epochs` | 2 | |
| `--max_length` | required | 12048 |
| `--max_steps` | -1 | cap for pilots |
| `--limit` | 0 | train on the first N examples only |
| `--accum` | 4 | gradient accumulation |
| `--lora` | off | LoRA (r 64) instead of a full fine-tune; use a learning rate around 1e-4 |

### `jobs/distill.py`: Stage 2

| Option | Default | Meaning |
|---|---|---|
| `--student` | required | `Qwen/Qwen3-1.7B` for S2, the S1 repo for S3 |
| `--teacher` | `Qwen/Qwen3-8B` | |
| `--data` | `harsha-2025/writer-distill-prompts` | only the `prompt` column of `train` is used |
| `--out` | required | Hub model repo |
| `--lr` | 1e-6 | S2 used 2e-5 |
| `--beta` | 1.0 | generalized JSD; 1.0 is reverse KL |
| `--max_completion_length` | 2048 | |
| `--max_model_len` | 12048 | for the colocated vLLM engine |
| `--epochs`, `--max_steps` | 1, -1 | S2 used 60 steps |
| `--accum` | 4 | |
| `--vllm_mem` | 0.3 | GPU share for vLLM |
| `--save_steps` | 20 | |
| `--no_push` | off | skip the Hub push (pilots) |

### `jobs/hello.py`

`--out_repo <repo>`: prints the Python version, the GPU and whether `HF_TOKEN` is set, then pushes one row. A smoke
test for the Jobs setup.

## Local scripts

| Command | What it does |
|---|---|
| `uv run python scripts/build_question_pool.py` | writes 130 drafted questions to `data/questions_pool.jsonl` and checks them against the CI items |
| `uv run python scripts/export_registries.py [--workers 3] [--limit N]` | runs each question through MARA and saves the registry its Writer received; resumable |
| `uv run python scripts/validate_registries.py` | checks the exported registries |
| `uv run python scripts/token_stats.py` | counts Qwen3 tokens for prompts and reference reports |
| `uv run python scripts/make_splits.py [--promote_spare N] [--no-push]` | builds and pushes train, val and test |
| `uv run python scripts/generate_api.py [--split val] [--model openai/gpt-4o-mini]` | the API baseline, in the same row format as `jobs/generate.py` |
| `uv run python scripts/filter_teacher.py [--config T_train]` | code filters on teacher samples |
| `uv run python scripts/build_sft_dataset.py [--no-push]` | builds and pushes the SFT dataset with a card |
| `uv run python scripts/check_template.py [--student Qwen/Qwen3-1.7B]` | checks the SFT string against the inference string |
| `uv run python scripts/judge_outputs.py --split <s> --models <ids...> [--limit N]` | judges every rendered report; resumable |
| `uv run python scripts/summarize.py --split <s> --models <ids...>` | means and failure rates on judged reports |
| `uv run python scripts/make_labeling_set.py [--split val] [--models S0 T]` | blind labelling page and key |
| `uv run python scripts/label_agreement.py --labels <file>` | weighted kappa between labels and the judge |
| `uv run python scripts/final_stats.py [--models API T S0 S1 S2]` | final test statistics and table |
| `uv run python scripts/plots.py` | the two charts |
| `scripts/run_opd.sh <tag> <student> <lr> <beta> <max_steps> [epochs]` | one on-policy run on Jobs, then its val outputs |

## Hub datasets and models

All private, under `harsha-2025/`.

| Repo | Contents |
|---|---|
| `writer-distill-prompts` | splits `train`, `val`, `test`; columns `id`, `question`, `kind`, `bucket`, `registry`, `prompt`, `api_report`, `test_part`, `prompt_tokens` |
| `writer-distill-teacher-data` | split `train`, 68 rows; columns `prompt`, `completion` (TRL conversational prompt-completion) |
| `writer-distill-eval-outputs` | one config per `<model_id>_<split>`; columns `id`, `model_id`, `sample`, `raw_text`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `gen_seconds`, `total_completion_tokens` |
| `qwen3-1.7b-writer-sft-lr2e5` | S1 |
| `qwen3-1.7b-writer-opd-lr2e5` | S2 |

## Result files

| File | Written by |
|---|---|
| `results/judgments_<split>.jsonl` | `judge_outputs.py`: one row per judged report with `id`, `model_id`, `sample`, `scores` and cost |
| `results/baselines_<split>.json`, `notes/baselines_<split>.md` | `summarize.py` |
| `results/final_test.json`, `results/final_table.md` | `final_stats.py` |
| `results/quality_by_model.png`, `results/quality_vs_cost.png` | `plots.py` |
| `results/judge_check_small_models.json`, `results/judge_check_final_students.json` | `label_agreement.py` |
| `results/teacher_filter_stats.json`, `results/teacher_filter_pilot.json` | `filter_teacher.py` |
| `results/registry_validation.json` | `validate_registries.py` |
| `results/token_stats.json` | `token_stats.py` |

## Code map

| Path | Role |
|---|---|
| `src/model_distillation/prompts.py` | the Writer messages |
| `src/model_distillation/metrics.py` | code checks on a raw output |
| `src/model_distillation/outputs.py` | Hub loaders for prompts and outputs |
| `src/model_distillation/stats.py` | bootstrap helpers |
| `jobs/` | GPU scripts for Hugging Face Jobs |
| `scripts/` | local pipeline scripts |
| `tests/` | pytest suite |
| `notes/` | decisions, pilots, learning-rate choices, judge checks |
| `results/` | judgments, tables, charts |
