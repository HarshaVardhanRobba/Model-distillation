[← Back to README](../README.md)

# Testing

This project has two kinds of checks: an offline test suite for the shared code, and checks on the data and the
models that run as part of the pipeline and save their results.

## Offline test suite

```bash
uv run pytest            # same command on Windows, Linux and macOS
```

8 test functions in 2 files under `tests/`. Last run (2026-12-23): 8 passed in 9.8 s. No GPU, network or keys are
needed, but the LLM-as-judge package must be installed (see [SETUP.md](SETUP.md)), because the tests import its
Writer parser and prompt.

| File | Test functions | Covers |
|---|---|---|
| `test_metrics.py` | 6 | `metrics.check()`: a valid report, JSON inside a code fence, broken JSON, an invented id counted before the renderer removes it, a report with no valid citation failing to render, think leaks and truncation |
| `test_prompts.py` | 2 | `build_messages()`: system then user message with the registry unchanged, and a system prompt that starts with MARA's `WRITER_SYSTEM` and carries the JSON instruction |

`test_prompts.py` holds a copy of MARA's Writer prompt. If MARA changes its prompt, the test fails until both are
updated, so training prompts cannot drift from production silently.

## Data checks

Each runs locally and writes its result to `results/`.

| Script | Checks | Result file |
|---|---|---|
| `scripts/build_question_pool.py` | drafted questions do not overlap the 40 CI items (leakage check) | printed |
| `scripts/validate_registries.py` | every exported row has a registry and a completed status, no duplicate questions, counts per split, kind and bucket, findings and characters per registry | `results/registry_validation.json` |
| `scripts/token_stats.py` | prompt and reference report lengths in Qwen3 tokens, per split and for the CI items | `results/token_stats.json` |
| `scripts/make_splits.py` | no question appears in two splits | fails the run |

```bash
uv run python scripts/validate_registries.py
uv run python scripts/token_stats.py
```

## Teacher data filter

`scripts/filter_teacher.py` applies code rules to every teacher sample (see
[ARCHITECTURE.md](ARCHITECTURE.md#how-the-teachers-reports-become-training-data)) and reports why samples were
dropped.

```bash
uv run python scripts/filter_teacher.py --config T_train
```

| Reported | Why it matters |
|---|---|
| samples passing, pass rate | how often the teacher writes a clean report |
| prompts kept and dropped, with ids | the training set size and which items have no clean sample |
| drop reasons | which rule removes samples |
| kept per `kind` and `bucket` | the filter must not empty a whole category, such as adversarial questions |

## Chat template check

`scripts/check_template.py` checks, with the tokenizer only, that every SFT training string starts with exactly the
string the model sees at inference, as text and as tokens.

```bash
uv run python scripts/check_template.py --student Qwen/Qwen3-1.7B
```

A mismatch would train the student on a prefix it never sees when it is used. Result: 0 of 68 mismatches
(`notes/template_check.md`).

## Output checks on every model

`metrics.check()` runs on every generated report before judging, and `scripts/summarize.py` and
`scripts/final_stats.py` report the rates.

| Check | Fails when |
|---|---|
| `parse_ok` | the output is not one valid `ReportDraft` JSON object |
| `render_ok` | the research assistant's renderer rejects it, for example because no citation is valid |
| `invalid_ids` | a cited id is not in the registry (counted before the renderer strips it) |
| `think_leak` | a `<think>` block contains text |
| `truncated` | generation stopped at the token limit |

## Pilot runs

Each training job was first run small, to catch out-of-memory errors and wrong settings before paying for a full
run.

| Pilot | Command shape | Found |
|---|---|---|
| HF Jobs smoke test | `jobs/hello.py --out_repo <repo>` | the job sees the GPU and the token, and can push to the Hub |
| Teacher generation | `jobs/generate.py --limit 10 --tag _pilot` | 19 of 20 samples pass the filter (`results/teacher_filter_pilot.json`) |
| SFT | `jobs/sft.py --max_steps 30` | no OOM, about 4 s per step, `warmup_ratio` missing in this TRL version |
| On-policy distillation | `jobs/distill.py --max_steps 10 --no_push` | no OOM with 10K-token prompts, about 18 s per step, completions close their JSON |

Details are in `notes/pilot.md`.

## Judge check

The judge's scores are only useful if they agree with careful labels on this project's reports, which come from
smaller models than the ones the judge was calibrated on.

```bash
uv run python scripts/make_labeling_set.py --split val --models S0 T   # writes data/labeling/label_viewer.html
uv run python scripts/label_agreement.py --labels data/labeling/my_labels.json
```

`make_labeling_set.py` builds a page with 30 reports, model names hidden, and a separate key file. After labelling,
`label_agreement.py` computes weighted kappa per criterion, per model and overall, next to the CI kappas. It was run
twice: on val reports from S0 and T, and on test reports from S2 and T. Results are in
[RESULTS.md](RESULTS.md#judge-check).
