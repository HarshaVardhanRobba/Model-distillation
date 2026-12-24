[← Back to README](../README.md)

# The connected projects

This repo is one of five projects that work as one system: one researches the live web and writes cited reports,
one answers from a knowledge graph of papers, one measures report quality, one keeps every model call running, and
this one trains a small model to write the reports.

```
 ┌──────────────────────────────────┐  frozen registries   ┌──────────────────────────────────┐
 │ Multi-Agent Research Assistant   ├─────────────────────►│ Writer Distillation              │
 │ live web research, cited reports │                      │ (this repo)                      │
 │ Writer step: registry -> report  │◄ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┤ Qwen3-8B teaches Qwen3-1.7B      │
 └───────┬───────────────▲──────────┘  student as Writer   └───────────────┬──────────────────┘
         │               │             (not done yet)                      │ every report
         │ POST /ask     │ every LLM call                                  ▼
         ▼               │                                 ┌──────────────────────────────────┐
 ┌───────────────────┐ ┌─┴──────────────────────────┐      │ LLM-as-judge                     │
 │ Graph RAG         │ │ Self-Healing LLM Gateway   │      │ Writer contract, judge,          │
 │ arXiv papers,     │ │ failover, cost per call    │      │ human calibration, CI gate       │
 │ cited answers     │ └────────────────────────────┘      └──────────────────────────────────┘
 └───────────────────┘
```

| Project | Job | Repo |
|---|---|---|
| **Writer Distillation** | Trains a 1.7B model to write the research assistant's reports | this repo |
| **Multi-Agent Research Assistant** | Researches a question on the live web and returns a cited report | [Multi-agent-research-assistance](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) |
| **LLM-as-judge** | Scores reports against a rubric, calibrated against human labels; gates the research assistant's CI | [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) |
| **Graph RAG** | Answers questions about arXiv papers with a knowledge graph plus vector search | [Graph-Rag](https://github.com/HarshaVardhanRobba/Graph-Rag) |
| **Self-Healing LLM Gateway** | Keeps model calls running through provider outages and attributes their cost | [Self-healing-LLM-gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) |

## Multi-Agent Research Assistant (MARA)

Researches a question with a planner, parallel researchers, a supervisor and a Writer, and returns a report where
every claim cites a checked finding.

**What this repo takes from it.** `scripts/export_registries.py` sends each drafted question to MARA's
`POST /research`, polls until the run finishes, reads the trace, and saves the exact registry its Writer received.
127 registries were exported, for $1.55. Every model here writes from those frozen registries, so differences come
from the writer, not from different web results.

**What it would get back.** The distilled student, served with vLLM, as its Writer. Not done yet.

## LLM-as-judge

A judge model that scores reports against a rubric, a Postgres database for calibrating it against human labels, and
the CI gate for the research assistant.

**What this repo uses from it.** It is installed in editable mode from a sibling folder and supplies:

| From `llm_as_judge` | Used for |
|---|---|
| `writer.WRITER_SYSTEM_A`, `writer.JSON_INSTRUCTION` | the system prompt for every model, in training and evaluation |
| `writer._parse`, `writer.render`, `writer.finding_ids`, `writer._CITATION` | parsing, rendering and citation checks in `metrics.check()` |
| `judge.judge` | scoring every rendered report (`report_v2`, `openai/gpt-6-luna`) |
| the 40 CI items | the core of the 49-item test set |
| the CI kappas (0.53, 0.42, 0.82) | the baseline for this repo's judge checks |

## Graph RAG

Answers questions about arXiv papers from a knowledge graph and a vector index, with every citation checked.

**How it connects here.** MARA can send sub-questions to Graph RAG's `POST /ask` and turn the answers into findings,
so registries can contain Graph RAG findings. In the registries exported for this project, none did
(`with_graphrag_source: 0` in `results/registry_validation.json`).

## Self-Healing LLM Gateway

An OpenAI-compatible gateway in front of several model providers, with circuit breakers, failover, queued jobs and
cost per call.

**How it connects here.** It routes MARA's model calls today. Once the student is served, the gateway could route
the Writer to it with the API model as failover. Not done yet.
