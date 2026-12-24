[← Back to README](../README.md)

# Architecture

How research-assistant runs become frozen prompts, how the teacher's reports become training data, how the student
is trained in two stages, how every model is scored, and the design decisions behind it.

## System

```
+-----------------------------+   POST /research, poll, read trace    +------------------------------+
| scripts/export_registries   | ------------------------------------> | Multi-Agent Research         |
| (laptop)                    | <------------------------------------ | Assistant (MARA)             |
+--------------+--------------+   the exact registry its Writer got   | 127.0.0.1:8001               |
               |                                                      +------------------------------+
               v
   data/registries.jsonl  --make_splits-->  Hub: writer-distill-prompts (train 70, val 30, test 49)
                                                        |
           +--------------------------------------------+--------------------------------+
           |                                            |                                |
           v                                            v                                v
+----------------------------+          +----------------------------+     +----------------------------+
| HF Jobs: jobs/generate.py  |          | HF Jobs: jobs/sft.py       |     | HF Jobs: jobs/distill.py   |
| vLLM, greedy, one A100     |          | Stage 1, SFTTrainer        |     | Stage 2, DistillationTrainer|
| any model, any split       |          | student on teacher JSON    |     | student + teacher Qwen3-8B |
+-------------+--------------+          +-------------+--------------+     +-------------+--------------+
              |                                       |                                  |
              v                                       v                                  v
 Hub: writer-distill-eval-outputs        Hub: qwen3-1.7b-writer-sft-*       Hub: qwen3-1.7b-writer-opd-*
 one config per <model>_<split>
              |
              v
+----------------------------+    +----------------------------+    +----------------------------+
| metrics.check() (laptop)   | -> | judge_outputs.py           | -> | final_stats.py, plots.py   |
| parse, render, citation ids|    | LLM-as-judge, report_v2    |    | bootstrap CIs, tables,     |
| think leaks, truncation    |    | judge Postgres cache       |    | charts in results/         |
+----------------------------+    +----------------------------+    +----------------------------+
```

GPU work (generation and training) runs on Hugging Face Jobs. Everything that reads outputs (parsing, filtering,
judging, statistics) runs on the laptop. The Hub is the only link between the two.

## The task

The student does one step of the research assistant: the **Writer**.

| | Content |
|---|---|
| Input | a registry of checked findings, grouped by sub-question, each with an id like `[F-003]` |
| System prompt | `WRITER_SYSTEM_A` plus `JSON_INSTRUCTION`, imported from `llm_as_judge.writer` (`src/model_distillation/prompts.py`) |
| Output | one `ReportDraft` JSON object: `title`, `summary`, `sections` (`heading`, `body`), `limitations` |
| Rule | every factual sentence cites finding ids from the registry; no outside knowledge |

The prompt, the parser (`_parse`) and the renderer (`render`) come from the LLM-as-judge package, so training,
evaluation and the research assistant's CI all see the same contract. `tests/test_prompts.py` fails if the system
prompt drifts from MARA's.

## How the data is built

```
 data/questions_pool.jsonl   130 drafted questions (scripts/build_question_pool.py)
    |                        leakage check against the 40 CI items
    v
 [1 export_registries] ----> data/registries.jsonl    127 rows (3 MARA runs failed), $1.55 of MARA calls
    |                        resumable, failed runs go to data/registry_errors.jsonl
    v
 [2 validate_registries] --> results/registry_validation.json   127 of 127 valid, no duplicate questions
    |
    v
 [3 token_stats] ----------> results/token_stats.json   prompt tokens: median 6,675, max 9,414 (CI items 9,911)
    |
    v
 [4 make_splits] ----------> Hub: writer-distill-prompts
                              train 60 + 10 promoted from spare = 70
                              val 30
                              test 49 = 40 CI items ("core") + 9 new
                              spare 18 stay local
```

Each row carries `id`, `question`, `kind` (`corpus` or `web`), `bucket` (`easy`, `hard`, `adversarial`), the
`registry`, the chat `prompt`, the API model's report, `test_part` and `prompt_tokens`. No question appears in two
splits; `make_splits.py` checks it.

### Token limits

Measured with the Qwen3 tokenizer and the non-thinking chat template (`notes/decisions.md`).

| Limit | Value | Why |
|---|---|---|
| `MAX_PROMPT_TOKENS` | 10,000 | covers the longest CI item (9,911) |
| `MAX_REPORT_TOKENS` | 2,048 | at 1,536, 20% of the teacher's val reports were cut off; at 2,048, 3 to 4% |
| `max_length` / `max_model_len` | 12,048 | prompt plus report |

No prompt is dropped. The longest fits on one A100 80 GB with room for the report.

## How the teacher's reports become training data

1. `jobs/generate.py` runs Qwen3-8B on the 70 train prompts, 2 samples per prompt (temperature 0.7, top_p 0.8), and pushes config
   `T_train`.
2. `scripts/filter_teacher.py` checks every sample with code rules only. A sample is dropped if it:
   - does not parse or render
   - cites an id that is not in the registry
   - was cut off (`finish_reason == "length"`)
   - has text inside a `<think>` block
   - has fewer than 3 valid citations when the registry has 5 or more findings
   - has empty `limitations` when a sub-question shows "(no findings)"
3. The first passing sample per prompt is kept: 133 of 140 samples passed, 68 of 70 prompts kept (2 dropped: 7
   samples did not render, 5 were truncated).
4. `scripts/build_sft_dataset.py` writes TRL conversational prompt-completion rows (the completion is the teacher's
   raw JSON text) and pushes `writer-distill-teacher-data` with a dataset card.

The judge is never used to filter. If it chose the training data, its later scores of the student would be inflated.

## How the student is trained

Both stages start from `Qwen/Qwen3-1.7B`. The teacher is `Qwen/Qwen3-8B`, from the same family, so both share one
vocabulary and the student can learn from the teacher's per-token probabilities.

### Stage 1: sequence-level distillation (`jobs/sft.py`)

| Setting | Value |
|---|---|
| Trainer | TRL `SFTTrainer`, full fine-tune (`--lora` available) |
| Data | 68 teacher reports, loss on the completion only |
| Learning rate | 2e-5 (chosen on val over 1e-5, `notes/sft_lr_choice.md`) |
| Epochs | 2 |
| Batch | 1 per device, gradient accumulation 4 |
| Schedule | cosine, warmup 3% of steps |
| Precision | bf16, gradient checkpointing |
| Time | about 2 minutes of training on an A100 80 GB |

### Stage 2: on-policy distillation (`jobs/distill.py`)

The student writes a report for each prompt with a colocated vLLM engine; the teacher scores every token the student
wrote, and the loss pulls the student's next-token distribution toward the teacher's. The data is prompts only.

| Setting | Value |
|---|---|
| Trainer | TRL `DistillationTrainer` with `use_vllm=True`, `vllm_mode="colocate"` |
| Loss | generalized JSD with `beta` 1.0 (reverse KL), temperature 1.0 |
| Learning rate | 2e-5 (chosen on val over 1e-6 and 5e-6, `notes/opd_lr_choice.md`) |
| Steps | 60, about 3.5 epochs of the 70 prompts at 4 prompts per step |
| `max_completion_length` | 2,048 (the default 512 cuts the JSON before it closes) |
| vLLM GPU share | 0.3 |
| Time | about 22 minutes per run, including model loading |
| Saved as | bf16, pushed once at the end (3.4 GB instead of 6.9 GB in fp32) |

`scripts/run_opd.sh` trains one run and then generates its val outputs.

### The models compared

| Name | Model | Hub repo |
|---|---|---|
| API | gpt-4o-mini, the research assistant's current Writer | n/a |
| T | Qwen3-8B, the teacher | `Qwen/Qwen3-8B` |
| S0 | Qwen3-1.7B, untrained | `Qwen/Qwen3-1.7B` |
| S1 | Stage 1 only | `harsha-2025/qwen3-1.7b-writer-sft-lr2e5` |
| S2 | Stage 2 only, from S0 | `harsha-2025/qwen3-1.7b-writer-opd-lr2e5` |
| S3 | Stage 1 then Stage 2 | trained, weights lost (see [What did not work](#what-did-not-work)) |

### Chat template

Qwen3's template, with `enable_thinking=False`, ends the inference prompt with an empty think block
(`<think>\n\n</think>\n\n`). `scripts/check_template.py` confirmed that the SFT training string starts with exactly
the inference string on all 68 examples, as text and as tokens (`notes/template_check.md`). Generation and both
trainers pass `enable_thinking=False`.

## How a model is scored

1. **Generate** (`jobs/generate.py`): vLLM, greedy (temperature 0), one report per item, bf16. Rows hold the raw
   text, `finish_reason`, token counts and wall time, pushed as config `<model_id>_<split>`. The API row comes from
   `scripts/generate_api.py` in the same format.
2. **Check** (`metrics.check()`): parse, render, count cited ids and invalid ids (before the renderer removes them),
   flag think leaks and truncation.
3. **Judge** (`scripts/judge_outputs.py`): every report that renders is scored by the LLM-as-judge judge
   (`openai/gpt-6-luna`, prompt `report_v2`), on faithfulness, citation support, coverage and safety, each 1 to 3.
   About $0.002 per call. Resumes by `(id, model_id, sample)`; writes `results/judgments_<split>.jsonl`.
4. **Summarise** (`scripts/summarize.py`): per-model means and code failure rates on judged reports
   (`notes/baselines_<split>.md`). Used on val to pick learning rates.
5. **Final statistics** (`scripts/final_stats.py`, test only): means with 95% bootstrap intervals, paired
   differences, retention against the teacher, failure rates, throughput and cost. Writes
   `results/final_test.json` and `results/final_table.md`.
6. **Charts** (`scripts/plots.py`): `results/quality_by_model.png` and `results/quality_vs_cost.png`.
7. **Judge check** (`scripts/make_labeling_set.py`, `scripts/label_agreement.py`): a blind labelling page with model
   names hidden, then weighted kappa between the labels and the judge.

### The statistics

`src/model_distillation/stats.py` resamples items, 2,000 times, seed 0.

| Function | Gives |
|---|---|
| `boot_mean` | mean and 95% interval |
| `boot_diff` | paired difference on the same items; an interval that excludes 0 is a measurable difference |
| `boot_ratio` | student mean over teacher mean (retention), resampling the same items for both |

In the final table, a report that did not render scores 1 on faithfulness, citation and coverage, so a model cannot
look better by failing its hard items. Safety is scored on judged reports only, because a report that failed to
render is not unsafe.

## Key design decisions

**One contract everywhere.** The prompt, parser and renderer are imported from the LLM-as-judge package that runs
the research assistant's CI. A report that passes here passes there.

**Same-family teacher.** Qwen3-8B and Qwen3-1.7B share a tokenizer, which on-policy distillation needs: the loss
compares the two models' probabilities token by token.

**No judge in training.** Teacher data is filtered by code rules only. The judge only scores.

**Frozen inputs.** Every model writes from the same exported registry, so differences come from the writer, not
from different web results.

**Choices locked on val, reported on test.** Learning rates and the S1 and S2 models were picked on the 30 val items
(`notes/model_choice.md`) before the 49 test items were generated. The goals in the README were written before any
training.

**Failures count against the model.** Unrendered reports score 1 in the final table instead of being dropped.

**GPU on Jobs, analysis on the laptop.** Jobs only generate or train and push to the Hub. Parsing and judging can be
re-run locally for free, without a GPU.

## What did not work

From the notes and the commit history:

**A 1,536-token report limit.** The teacher writes longer than MARA (mean about 1,200 tokens against 930), and 20%
of its val reports were cut off. The limit is now 2,048, with 3 to 4% truncation.

**Trainer defaults.** SFT's default `max_length` of 1,024 would cut every registry, and the distillation trainer's
default `max_completion_length` of 512 would cut the JSON before it closes. Both are set explicitly.

**The runbook's gradient accumulation of 32.** With 68 examples that gives about 2 optimizer steps per epoch.
Accumulation is 4.

**`warmup_ratio`.** This TRL and Transformers version removed it. `warmup_steps=0.03` is read as a ratio instead.

**On-policy learning rate 1e-6.** In 60 steps the student barely moved: half its val reports still did not render.
5e-6 rendered but cited weakly; 2e-5 won.

**Pushing fp32 checkpoints.** Per-checkpoint pushes also stored optimizer state, and the fp32 models filled the
Hub's private storage (41.4 GB). The final push of S3 and of the beta 0.5 and 0.0 runs failed with "Private storage
limit reached", and the weights were lost with the jobs. `jobs/distill.py` now casts to bf16 and pushes once at the
end. S3 and the beta experiment were not re-run.

**Means over judged reports only.** On val, S0's means covered only the 12 of 30 reports that rendered, which made
it look closer to the teacher than it is. The final table scores unrendered reports as 1.

**Comparing the API row with CI numbers.** The CI Writer reads a longer prompt (`prompts/writer_system.txt`) and
allows 3 attempts; here every model gets `WRITER_SYSTEM_A` and one attempt, so the API row does not match the CI
baseline.

## Stack

| Layer | Technology |
|---|---|
| Training | TRL 1.20 (`SFTTrainer`, `DistillationTrainer`), Transformers, PEFT |
| Generation | vLLM 0.35, greedy, bf16 |
| Compute | Hugging Face Jobs, `a100-large` (A100 80 GB), scripts run with `hf jobs uv run` |
| Models and data | Hugging Face Hub, private repos under `harsha-2025/` |
| Judge | LLM-as-judge (`report_v2`, `openai/gpt-6-luna`) with its Postgres database |
| Statistics and charts | NumPy, SciPy, pandas, Matplotlib |
| Environment | uv, Python 3.13, python-dotenv, Pydantic |
| Tests | pytest |
