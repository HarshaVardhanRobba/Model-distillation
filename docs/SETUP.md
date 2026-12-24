[← Back to README](../README.md)

# Setup and running

## Prerequisites

- [uv](https://docs.astral.sh/uv/), which installs Python 3.13 (`.python-version` pins 3.13.5)
- The [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) repo cloned next to this one. `pyproject.toml`
  installs it in editable mode from `../LLM-as-judge/LLM as judge`; the Writer prompt, parser, renderer and judge
  all come from it.
- A [Hugging Face](https://huggingface.co) account and token with write access, for the Hub and for Jobs (Jobs needs
  a paid plan or credits)
- For judging only: an API key for the judge model and the judge's Postgres database, as in LLM-as-judge
- For exporting new registries only: the
  [Multi-Agent Research Assistant](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) running on
  `127.0.0.1:8001`

| OS | uv |
|---|---|
| Windows | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| macOS | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |

## Install

**Windows (PowerShell)**

```powershell
Copy-Item .env.example .env     # then fill in the values below
uv sync                         # .venv with Python 3.13, this package and LLM-as-judge
uvx hf auth login               # Hub and Jobs token
uv run pytest                   # 8 tests, no GPU or network
```

**Linux and macOS (bash or zsh)**

```bash
cp .env.example .env            # then fill in the values below
uv sync                         # .venv with Python 3.13, this package and LLM-as-judge
uvx hf auth login               # Hub and Jobs token
uv run pytest                   # 8 tests, no GPU or network
```

| Variable | Value | Needed for |
|---|---|---|
| `HUB_PROMPTS` | `<your-hf-username>/writer-distill-prompts` | everything that reads prompts; defaults to `harsha-2025/...` |
| `HUB_TEACHER_DATA` | `<your-hf-username>/writer-distill-teacher-data` | building the SFT dataset |
| `HUB_OUTPUTS` | `<your-hf-username>/writer-distill-eval-outputs` | everything that reads model outputs |
| `DATABASE_URL` | the judge's Postgres, e.g. `postgresql://judge:judge@localhost:5435/judge` | judging |
| `EVAL_JUDGE_MODEL` | `openai/gpt-6-luna` | judging |
| `EVAL_JUDGE_PROMPT` | `report_v2` | judging |
| `MODEL_API_KEY` | the model provider key that LLM-as-judge reads | judging, `generate_api.py` |

The Hub repos under `harsha-2025/` are private. To reproduce from scratch, point the variables at your own account
and run the pipeline below.

## Reproduce the tables from saved results

No GPU or model calls. The judgments are in git; the model outputs are read from the Hub.

```bash
uv run python scripts/final_stats.py   # results/final_test.json and results/final_table.md
uv run python scripts/plots.py         # results/quality_by_model.png and results/quality_vs_cost.png
```

## Run the full pipeline

The order follows the steps in the notes. Steps marked **Jobs** run on Hugging Face Jobs and spend credits; the rest
run locally.

| Step | Command |
|---|---|
| 1. Draft questions | `uv run python scripts/build_question_pool.py` |
| 2. Export registries from MARA | `uv run python scripts/export_registries.py --workers 3` |
| 3. Validate and count tokens | `uv run python scripts/validate_registries.py` then `uv run python scripts/token_stats.py` |
| 4. Build and push splits | `uv run python scripts/make_splits.py --promote_spare 10` |
| 5. **Jobs:** teacher on train | `jobs/generate.py --model Qwen/Qwen3-8B --model_id T --split train --samples 2 --temperature 0.7 --top_p 0.8` |
| 6. Filter teacher samples | `uv run python scripts/filter_teacher.py --config T_train` |
| 7. Build and push SFT data | `uv run python scripts/build_sft_dataset.py` |
| 8. Check the chat template | `uv run python scripts/check_template.py` |
| 9. **Jobs:** Stage 1 | `jobs/sft.py --data <teacher data repo> --out <S1 repo> --lr 2e-5 --max_length 12048` |
| 10. **Jobs:** Stage 2 | `scripts/run_opd.sh opd-lr2e5 Qwen/Qwen3-1.7B 2e-5 1.0 60` |
| 11. **Jobs:** generate test outputs | `jobs/generate.py --model <repo> --model_id <name> --split test`, once per model |
| 12. API baseline | `uv run python scripts/generate_api.py --split test` |
| 13. Judge | `uv run python scripts/judge_outputs.py --split test --models API T S0 S1 S2` |
| 14. Statistics and charts | `uv run python scripts/final_stats.py` then `uv run python scripts/plots.py` |

A Jobs step is launched like this (from `scripts/run_opd.sh`):

```bash
hf jobs uv run --flavor a100-large --timeout 1h -s HF_TOKEN jobs/generate.py -- \
  --model harsha-2025/qwen3-1.7b-writer-opd-lr2e5 --model_id S2 --split test
```

Each job script declares its own dependencies in a `# /// script` header (TRL 1.20, vLLM 0.35), so they are not in
`pyproject.toml`. Training needs `--timeout 3h` for on-policy runs; SFT and generation fit in 1 hour.

On Windows, set `PYTHONUTF8=1` before running `hf jobs` from Git Bash, as `run_opd.sh` does.

## Download a trained student

```bash
uvx hf download harsha-2025/qwen3-1.7b-writer-opd-lr2e5 --local-dir ../models/writer-small-hf
```

S2's `model.safetensors` is 6.9 GB, because it was pushed in fp32 before `jobs/distill.py` was changed to save in
bf16. Models trained after that change are 3.4 GB.

Serve it with vLLM using the same prompt and template as training:

```python
from vllm import LLM, SamplingParams
from model_distillation.prompts import build_messages

llm = LLM(model="../models/writer-small-hf", max_model_len=12048, dtype="bfloat16")
out = llm.chat([build_messages(registry)], SamplingParams(temperature=0, max_tokens=2048),
               chat_template_kwargs={"enable_thinking": False})
```

Check the output with `model_distillation.metrics.check(out[0].outputs[0].text, registry)`.
