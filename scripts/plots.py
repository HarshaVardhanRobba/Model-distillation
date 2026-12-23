"""Step 6.6: charts from results/final_test.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "final_test.json").read_text(encoding="utf-8"))
MODELS = list(R["models"])
LABEL = {"API": "API (gpt-4o-mini)", "T": "T (Qwen3-8B)", "S0": "S0 (untrained 1.7B)", "S1": "S1 (SFT)", "S2": "S2 (on-policy)"}
COLORS = {"API": "#8a8a8a", "T": "#1f4e79", "S0": "#d9a441", "S1": "#3f8f6b", "S2": "#b5483f"}
CRITS = [("faithfulness", "Faithfulness"), ("citation_support", "Citation support"), ("coverage", "Coverage")]

fig, ax = plt.subplots(figsize=(9, 4.8))
w = 0.8 / len(MODELS)
for k, m in enumerate(MODELS):
    means = [R["models"][m]["all"][c]["mean"] for c, _ in CRITS]
    err = [[R["models"][m]["all"][c]["mean"] - R["models"][m]["all"][c]["ci"][0] for c, _ in CRITS],
           [R["models"][m]["all"][c]["ci"][1] - R["models"][m]["all"][c]["mean"] for c, _ in CRITS]]
    ax.bar([i + k * w for i in range(3)], means, w, yerr=err, capsize=3, label=LABEL[m], color=COLORS[m])
ax.set_xticks([i + 0.4 - w / 2 for i in range(3)], [n for _, n in CRITS])
ax.set_ylim(1, 3)
ax.set_ylabel("Judge score (1-3), mean with 95% CI")
ax.set_title("Writer quality on the test set (n = 49; a failed report counts as 1)")
ax.legend(fontsize=8, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "results" / "quality_by_model.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.8))
for m in MODELS:
    x = R["speed_cost"][m]["cost_per_1000_reports_usd"]
    y = R["models"][m]["all"]["faithfulness"]["mean"]
    ax.scatter(x, y, s=90, color=COLORS[m], zorder=3)
    ax.annotate(m, (x, y), textcoords="offset points", xytext=(7, 5), fontsize=9)
ax.set_xscale("log")
ax.set_xlim(0.45, 2.4)
ax.set_xticks([0.5, 0.75, 1, 1.5, 2], ["$0.50", "$0.75", "$1", "$1.50", "$2"])
ax.minorticks_off()
ax.set_xlabel("Cost per 1,000 reports (USD, log scale)")
ax.set_ylabel("Faithfulness (1-3)")
ax.set_title("Faithfulness against cost (GPU rows: batched, one A100 at $2.50/h)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "results" / "quality_vs_cost.png", dpi=150)
print("wrote quality_by_model.png, quality_vs_cost.png")
