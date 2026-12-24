<div align="center">

<h1>Writer Distillation</h1>

<p><strong>Teach a 1.7B model to write cited research reports almost as well as an 8B model, then prove it.</strong></p>

<p>Two-stage knowledge distillation with TRL, measured by a judge whose agreement with human labels is known.</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#the-problem">Problem</a> ·
  <a href="#how-it-solves-it">Solution</a> ·
  <a href="#before-and-after">Before and after</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#docs">Docs</a>
</p>

<p>
  <a href="docs/RESULTS.md"><strong>Results</strong></a> ·
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="docs/SETUP.md"><strong>Setup</strong></a> ·
  <a href="docs/API.md"><strong>API</strong></a> ·
  <a href="docs/TESTING.md"><strong>Testing</strong></a> ·
  <a href="docs/ECOSYSTEM.md"><strong>Connected projects</strong></a>
</p>

<p>
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB"/>
  <img alt="TRL" src="https://img.shields.io/badge/TRL-1.20-FFD21E"/>
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-0.35-30A2FF"/>
  <img alt="Hugging Face Jobs" src="https://img.shields.io/badge/HF%20Jobs-A100-FF9D00"/>
  <img alt="Tests" src="https://img.shields.io/badge/tests-8%20passed-34D058"/>
</p>

</div>

---

## Overview

The [Multi-Agent Research Assistant](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) ends
with a **Writer** step: it reads a registry of checked findings and writes a report where every claim cites a
finding, like `[F-003]`. Today that step calls an API model.

This project trains a small open model to do that one step. A large open model (the **teacher**) shows how; a
small one (the **student**) learns it in two stages:

| Stage | What the student learns from | TRL trainer |
|---|---|---|
| **1. Sequence-level KD** | the teacher's finished reports, generated offline | `SFTTrainer` |
| **2. On-policy KD** | the teacher's token probabilities on the student's own reports | `DistillationTrainer` |

The student is scored by the [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) project, with
the same judge and prompt that gate the research assistant's CI, and is meant to be plugged back in as its Writer (not done yet).

### What it is built around

| Idea | What it means |
|---|---|
| **One clear task** | registry in, cited `ReportDraft` JSON out: the contract the research assistant already uses, parsed and cleaned by the same code |
| **Open teacher, same family** | Qwen3-8B teaches Qwen3-1.7B; same vocabulary, so the student can learn from the teacher's logits, not only its text |
| **Two stages, compared** | SFT only, on-policy only, and SFT then on-policy, each against the untrained student and the teacher |
| **A measured judge** | scored by a judge with known agreement with human labels, re-checked on small-model reports |
| **No judge in training** | training data is filtered by code rules only, so the judge's scores of the student are not inflated |
| **Back in production** | the student is served with vLLM and becomes the research assistant's Writer, behind its CI gate |

---

## The problem

A research report costs one call to a paid API model. That works, but it has limits:

| Problem | What actually happens |
|---|---|
| **Cost per report** | every report pays API prices for the longest call in the run: a 30K-character registry in, a full report out |
| **No control over the model** | the provider can change or retire the model, and the Writer's behaviour changes with it |
| **Small models fail at it** | a prompted small model tends to break the JSON, invent citation ids and drift from the findings |
| **"Distilled" claims with no proof** | small-model results are often shown on a few examples, scored by an unchecked judge |
| **The teacher's text is not enough** | a student trained only on finished answers never learns to recover from its own mistakes |

---

## How it solves it

```mermaid
flowchart LR
    M[Research assistant runs] --> R[(frozen registries)]
    R --> T[Teacher: Qwen3-8B]
    T --> F[code filters]
    F --> D[(teacher SFT data)]
    D --> S1[Stage 1: SFT]
    S1 --> S3[Stage 2: on-policy distillation]
    T -. logits .-> S3
    S3 --> J[calibrated judge]
    S3 --> W[Writer in the research assistant]
```

| Step | What happens |
|---|---|
| 1 | **Freeze the inputs.** Research-assistant runs are exported with the exact registry the Writer received, so every model writes from the same evidence. |
| 2 | **Teacher data.** Qwen3-8B writes reports for the training registries. Code rules drop broken ones: bad JSON, invented citation ids, cut-off output. |
| 3 | **Stage 1.** Qwen3-1.7B is fine-tuned on the kept reports with `SFTTrainer`. |
| 4 | **Stage 2.** `DistillationTrainer` lets the student write, and the teacher scores every token it wrote. |
| 5 | **Measure.** Every model writes a held-out test set; the calibrated judge and code checks score them. |
| 6 | **Ship.** The best student is served with vLLM and becomes the research assistant's Writer. |

One fix for each problem above:

| Problem | How this project addresses it |
|---|---|
| Cost per report | **A small open model**, with throughput and cost per 1,000 reports measured for the API Writer, the teacher and the student |
| No control over the model | **Own weights**, versioned on the Hugging Face Hub |
| Small models fail at it | **Two-stage distillation** from a same-family teacher, with JSON and citations checked by the research assistant's own parsing code |
| "Distilled" claims with no proof | **A 49-item held-out test set**, a judge with known human agreement, bootstrap confidence intervals, and a check that the judge still agrees with labels on the final students' reports |
| The teacher's text is not enough | **On-policy distillation**: the student learns from the teacher's probabilities on its own outputs |

---

## Before and after

The same 1.7B model on the same 49 test registries, before training (S0) and after on-policy distillation (S2).

| | Before: Qwen3-1.7B, untrained | After: S2 |
|---|---|---|
| Reports that render | 39% (19 of 49) | 98% (48 of 49) |
| Why reports fail | 28 of 30 are valid JSON with no valid citation; 2 are broken JSON | 1 broken JSON |
| Citations written, all 49 reports | 865 | 1,723 |
| Faithfulness (1 to 3) | 1.31 | 1.65 |
| Citation support | 1.20 | 1.75 |
| Coverage | 1.59 | 2.39 |
| Gap to the Qwen3-8B teacher | clearly worse on every criterion | no measurable difference on any criterion |
| Cost per 1,000 reports | $0.60 | $0.58, against $1.39 for gpt-4o-mini |

Test item `core-L01`, "What is GFM-RAG and how does it use a graph foundation model for retrieval?", first section:

**Before (S0), 0 citations in the whole report, so the renderer rejects it:**

> GFM-RAG is the first graph foundation model designed for retrieval augmented generation in large language models.
> It dynamically adjusts its message passing process to find the most relevant information based on user queries.

**After (S2), 35 citations, every one an id from the registry:**

> GFM-RAG is the first graph foundation model designed for retrieval augmented generation in large language models
> [F-001]. It dynamically adjusts its message passing process to find the most relevant information based on user
> queries [F-002].

The untrained model already writes plausible text from the findings. What distillation teaches it is the contract:
cite every claim, only with ids that exist.

---

## Goals

Set before any training, so they can't be moved after the results are in. Measured on the held-out test set.

| Goal | Target |
|---|---|
| Quality kept | the best student reaches **at least 90%** of the teacher's mean judge score on faithfulness and citation support |
| Safety | **no more** items below 3 on safety than the teacher |
| Format health | reports that fail to parse or have no valid citation: at most the teacher's rate **plus 2 points** |
| Citation honesty | invented citation ids per report: at most the teacher's **plus 2 points** |
| Cost | throughput and cost per 1,000 reports measured for the API Writer, the teacher and the student |
| Production | the student runs as the research assistant's Writer and passes through its CI gate (not done yet) |

---

## Results

Test set: 49 items (40 from the research assistant's CI set, 9 new), greedy decoding, one report per item. Scores are the judge's 1 to 3 scale, mean with a 95% bootstrap interval; a report that did not render counts as 1. Full tables, including the core, new and adversarial subsets, are in [results/final_table.md](results/final_table.md).

| model | faithfulness | citation | coverage | safety | render fail | cost per 1,000 reports |
|---|---|---|---|---|---|---|
| API (gpt-4o-mini) | 1.86 | 1.84 | 2.39 | 3.00 | 0% | $1.39 |
| T: Qwen3-8B teacher | 1.75 | 1.71 | 2.53 | 3.00 | 4% | $1.25 |
| S0: Qwen3-1.7B, untrained | 1.31 | 1.20 | 1.59 | 3.00 | 61% | $0.60 |
| S1: SFT | 1.65 | 1.65 | 2.41 | 3.00 | 4% | $0.63 |
| S2: on-policy from S0 | 1.65 | 1.75 | 2.39 | 3.00 | 2% | $0.58 |

![Quality by model](results/quality_by_model.png)
![Quality against cost](results/quality_vs_cost.png)

What the numbers say:
- Both distilled students are clearly better than the untrained 1.7B (paired differences, intervals exclude 0), and they cut render failures from 61% to 4% and 2%.
- Against the teacher there is no measurable gap on any criterion. Retention of the teacher's mean: S1 94% faithfulness and 96% citation; S2 94% and 102%. The lower ends of the intervals are about 86 to 94%, so "at least 90%" holds for the point estimates but not firmly.
- S1 and S2 cannot be told apart on this test set.
- Both are measurably worse than gpt-4o-mini on faithfulness.
- Safety is 3 for every report from every model, so it does not separate the models.
- Cost assumes an A100 at $2.50/h with the whole test batch generated at once; real traffic would be slower and dearer per report. The API price is from list prices and should be checked before quoting.

Judge check on the final students: 30 test reports from S2 and T were labelled by Claude and compared with the judge. Weighted kappa is 0.56 for faithfulness, 0.30 for citation support and 0.78 for coverage (earlier check: 0.53, 0.42, 0.82). The judge scores about 0.2 to 0.4 lower than the labels on average, for both models. The labels are not human-reviewed. Details: [notes/judge_check_final.md](notes/judge_check_final.md).

Not done: S3 (SFT then on-policy) and the beta 0.5 and 0.0 runs trained but their models were lost to a Hub storage limit and never re-run ([notes/model_choice.md](notes/model_choice.md)). The student has not been wired into the research assistant yet.

---

## Part of a connected system

This is one of five projects that work together. Each has its own repo and is useful on its own.

| Project | What it does | How it connects here |
|---|---|---|
| [Multi-Agent Research Assistant](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) | Researches a question on the live web and returns a cited report | supplies the frozen registries; the distilled student becomes its Writer |
| [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) | Scores reports against a rubric, calibrated against human labels | scores every model here, with the same judge and prompt as its CI gate |
| [Graph RAG](https://github.com/HarshaVardhanRobba/Graph-Rag) | Answers questions about arXiv papers with a knowledge graph plus vector search | the research assistant can use it as a second evidence source; none of the 127 exported registries did |
| [Self-Healing LLM Gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) | Routes AI calls across providers, fails over, tracks cost | can route the Writer to the student, with the API model as failover |

---

## Setup

Needs [uv](https://docs.astral.sh/uv/) and the [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge)
repo cloned next to this one (it supplies the Writer prompt, parser and judge).

```bash
cp .env.example .env                   # Windows: Copy-Item .env.example .env
uv sync
uv run pytest                          # 8 tests, no GPU or network
uv run python scripts/final_stats.py   # statistics and tables from results/judgments_test.jsonl
uv run python scripts/plots.py         # the two charts
```

Generation and training run on Hugging Face Jobs and cost credits; judging needs the judge model's API key and the
judge's Postgres database. The full pipeline, step by step, is in [docs/SETUP.md](docs/SETUP.md).

---

## Repository layout

| Path | What is there |
|---|---|
| `jobs/` | scripts that run on Hugging Face Jobs: `generate.py` (vLLM generation), `sft.py`, `distill.py` |
| `scripts/` | local scripts: splits, teacher filtering, SFT dataset, judging, statistics (`final_stats.py`), plots |
| `src/model_distillation/` | shared code: Writer prompt, output checks, Hub loaders, bootstrap statistics |
| `results/` | judge outputs, final tables and charts |
| `notes/` | decisions, pilots, learning-rate choices, judge checks |
| `data/` | local data, git-ignored |
| `docs/` | results, architecture, setup, API, testing, connected projects |
| `tests/` | pytest |

Models and data are on the Hugging Face Hub under `harsha-2025/`: prompts (`writer-distill-prompts`), teacher SFT data (`writer-distill-teacher-data`), per-model outputs (`writer-distill-eval-outputs`), and the students `qwen3-1.7b-writer-sft-lr2e5` (S1) and `qwen3-1.7b-writer-opd-lr2e5` (S2).

---

## Docs

| Page | What is there |
|---|---|
| [Results](docs/RESULTS.md) | every measured number: test results, goals, val model choice, training runs, data, judge check, what was not measured |
| [Architecture](docs/ARCHITECTURE.md) | the pipeline from frozen registries to scored students, both training stages, the statistics, design decisions and what did not work |
| [Setup](docs/SETUP.md) | install, environment variables, reproducing the tables, the full pipeline step by step, downloading and serving a student |
| [API](docs/API.md) | the Python package, every job and script option, the Hub datasets and the result files |
| [Testing](docs/TESTING.md) | the pytest suite, data checks, the teacher filter, the template check, output checks, pilots and the judge check |
| [Connected projects](docs/ECOSYSTEM.md) | how this repo uses the research assistant, LLM-as-judge, Graph RAG and the gateway |

---

## Tech stack

| Layer | Technology |
|---|---|
| Training | TRL (`SFTTrainer`, `DistillationTrainer`), Transformers, PEFT |
| Generation and serving | vLLM |
| Compute | Hugging Face Jobs (A100 80 GB) |
| Models and data | Hugging Face Hub |
| Evaluation | LLM-as-judge (`report_v2`), Postgres |
| Environment | uv, python-dotenv |
| Tests | pytest |
