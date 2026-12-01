import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from src.common import RESULTS_DIR

METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "metrics_*.json"))):
        with open(path, encoding="utf-8") as f:
            rows.append(json.load(f))
    if not rows:
        print("no metrics_*.json found; run baselines / train_nn first")
        return

    rows.sort(key=lambda r: r["f1"], reverse=True)
    lines = ["| model | " + " | ".join(METRIC_KEYS) + " |",
             "|" + "---|" * (len(METRIC_KEYS) + 1)]
    for r in rows:
        cells = []
        for k in METRIC_KEYS:
            v = r.get(k)
            cells.append("%.4f" % v if isinstance(v, (int, float)) else "-")
        lines.append("| %s | %s |" % (r["model"], " | ".join(cells)))
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(RESULTS_DIR, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")

    labels = [r["model"] for r in rows]
    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, k in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax.bar(x + (i - 1.5) * width, [r[k] for r in rows], width, label=k)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    all_scores = [r[k] for r in rows for k in ("accuracy", "precision", "recall", "f1")]
    ax.set_ylim(max(0.0, min(all_scores) - 0.05), 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison (test set)")
    ax.legend(ncol=4, fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved:", out)


if __name__ == "__main__":
    main()