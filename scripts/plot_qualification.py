"""Plot measured posterior probabilities with separate vertical offsets for each series."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    models = {
        "two-state-bistable": "Noisy binary readout",
        "simple-mdp": "Fully observable state",
    }
    styles = {
        "Reference": ("#333333", "|", 0.20),
        "PyMDP": ("#151515", "o", 0.0),
        "RxInfer": ("#757575", "^", -0.20),
    }
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(ncols=2, figsize=(8, 3.05), sharex=True)
    for ax, (slug, name) in zip(axes, models.items(), strict=True):
        receipts = []
        for engine in ("pymdp", "rxinfer"):
            file = args.evidence / f"{engine}-{slug}.json"
            if file.exists():
                receipt = json.loads(file.read_bytes())
                if receipt["status"] == "passed":
                    receipts.append(receipt)
        if not receipts:
            raise ValueError(f"no native measurements for {slug}")
        values = {"Reference": receipts[0]["expected_posterior"]}
        values.update(
            {
                ("PyMDP" if r["backend"] == "pymdp" else "RxInfer"): r["posterior"]
                for r in receipts
            }
        )
        for label, vector in values.items():
            color, marker, offset = styles[label]
            ax.scatter(
                vector,
                [i + offset for i in range(len(vector))],
                marker=marker,
                c=color,
                s=52,
                label=label,
                zorder=4,
                linewidths=1.2,
            )
        count = len(values["Reference"])
        ax.set_title(name, loc="left", weight="bold")
        ax.set_yticks(range(count), [f"State {i}" for i in range(count)])
        ax.set_ylim(count - 0.45, -0.45)
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel("Posterior probability")
        ax.grid(axis="x", alpha=0.24)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    fig.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
