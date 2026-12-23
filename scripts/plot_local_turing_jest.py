"""Plot surprisal and comprehension from a saved local Turing Jest run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from run_local_turing_jest import comprehension_metrics

COLORS = ("#6b3fa0", "#126d65")
LABELS = ("Gemma 3 1B", "People")
CONDITIONS = {"J": "Jokes", "S": "Straight controls", "E": "Expected endings"}


def load_surprisal(path):
    values = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            item = row["Spreadsheet..Last_Event_Code"]
            value = float(row["Spreadsheet..Surprisal"])
            if values.setdefault(item, value) != value:
                raise ValueError(f"Conflicting surprisal values for item {item}")
    return values


def detection_rates(rows):
    model = mean(row["detection"]["answer"] == "Yes" for row in rows)
    human = mean(
        row["detection"]["human_sum"] / row["detection"]["human_trials"]
        if row["condition"] == "J" else
        1 - row["detection"]["human_sum"] / row["detection"]["human_trials"]
        for row in rows
    )
    return model, human


def surprisal_figure(rows, surprisal, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, layout="constrained")
    fig.suptitle("How the final word relates to humor judgments", fontsize=16)
    labels = []
    for column, condition in enumerate(("J", "S")):
        selected = sorted((r for r in rows if r["condition"] == condition),
                          key=lambda r: (surprisal[r["item"]], r["item"]))
        midpoint = len(selected) // 2
        bins = [selected[:midpoint], selected[midpoint:]]
        labels.append([f"{name}\n(n={len(group)} items)"
                       for name, group in zip(("Lower surprisal", "Higher surprisal"), bins)])
        detection = [detection_rates(group) for group in bins]
        appreciation = [
            (mean(int(r["appreciation"]["answer"]) for r in group),
             mean(r["appreciation"]["human_sum"] / r["appreciation"]["human_trials"] for r in group))
            for group in bins
        ]
        print(CONDITIONS[condition], "detection", detection, "appreciation", appreciation)
        for row_index, values in enumerate((detection, appreciation)):
            ax = axes[row_index, column]
            for i, (label, color) in enumerate(zip(LABELS, COLORS)):
                ax.plot([0, 1], [value[i] for value in values], color=color, marker=("o", "s")[i],
                        linestyle=("-", "--")[i], label=label)
            ax.grid(axis="y", alpha=0.23)
            if row_index == 0:
                ax.set_ylim(-0.05, 1.05)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_title(CONDITIONS[condition])
            else:
                ax.set_ylim(0.8, 5.2)
                ax.set_yticks(range(1, 6))
                ax.set_xticks([0, 1], labels[column])
    axes[0, 0].set_ylabel("Classified as a joke")
    axes[1, 0].set_ylabel("Mean funniness rating (1–5)")
    axes[0, 1].legend(loc="best", frameon=False)
    fig.savefig(output / "local-turing-jest-surprisal.png", dpi=180)
    plt.close(fig)


def comprehension_figure(rows, output):
    scores = comprehension_metrics(rows)
    metrics = ("precision", "recall", "f1")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    fig.suptitle("Comprehension by sentence type", fontsize=16)
    positions = range(len(metrics))
    for ax, (condition, group) in zip(axes, (("J", "jokes"), ("S", "straight"))):
        count = sum(row["condition"] == condition for row in rows)
        for offset, key, label, color in zip((-0.17, 0.17), ("model_items", "human"), LABELS, COLORS):
            values = [scores[group][key][metric] for metric in metrics]
            bars = ax.bar([position + offset for position in positions],
                          [0 if value is None else value for value in values],
                          width=0.31, color=color, label=label)
            labels = ["N/A" if value is None else f"{value:.1%}" for value in values]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.set_xticks(positions, ("Precision", "Recall", "F1"))
        ax.set_title(f"{CONDITIONS[condition]} · {count} items")
        ax.set_ylim(0, 1.09)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.23)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "local-turing-jest-comprehension.png", dpi=180)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("human_appreciation_csv", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = json.loads(args.manifest.read_text())["items"]
    args.output.mkdir(parents=True, exist_ok=True)
    surprisal_figure(rows, load_surprisal(args.human_appreciation_csv), args.output)
    comprehension_figure(rows, args.output)


if __name__ == "__main__":
    main()
