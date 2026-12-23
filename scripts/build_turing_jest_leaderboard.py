"""Build the three-provider Turing Jest report from completed study artifacts."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import correlation, mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.run_turing_jest_leaderboard import CHOICES, TASKS, load_inputs

SERIES = {
    "gemini": ("Gemini 4 Carbon", "#235b9f", "o"),
    "openai": ("GPT-6.2 Astra", "#754396", "s"),
    "anthropic": ("Claude Fable 5.2", "#a54d28", "D"),
    "human": ("People", "#166759", "^"),
}
CONDITIONS = {"J": "Jokes", "S": "Straight controls"}
METRICS = ("precision", "recall", "f1")


def load_answers(directory, protocol, cards):
    expected = {(card["item"], task) for card in cards for task in TASKS}
    models = {}
    for provider, model in protocol["models"].items():
        answers = {}
        for line in (directory / f"{provider}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["status"] in ("scored", "abstained"):
                key = (row["item"], row["task"])
                answer = row.get("answer")
                valid = answer in CHOICES[row["task"]] if row["status"] == "scored" else answer is None
                if key not in expected or row["model"] != model or not valid:
                    raise ValueError(f"Unexpected recorded response from {provider} on {key}")
                if key in answers:
                    raise ValueError(f"Duplicate scored response from {provider} on {key}")
                answers[key] = answer
        if set(answers) != expected:
            raise ValueError(f"{provider} has {len(answers)} of {len(expected)} required responses")
        models[provider] = answers
    return models


def tally(card, task, source, answers):
    positive = card["condition"] == "J" if task == "detection" else card["gold"] == "yes"
    if source == "human":
        record = card["human"][task]
        correct, total = record["human_sum"], record["human_trials"]
    else:
        prediction = answers[source][card["item"], task] == "yes"
        correct, total = int(prediction == positive), 1
    return (correct, 0, total - correct) if positive else (0, total - correct, 0)


def metrics(counts):
    tp, fp, fn = counts
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def rating(card, source, answers):
    if source == "human":
        record = card["human"]["appreciation"]
        return record["human_sum"] / record["human_trials"]
    answer = answers[source][card["item"], "appreciation"]
    return int(answer) if answer is not None else None


def mean_available(values):
    valid = [value for value in values if value is not None]
    return mean(valid) if valid else None


def yes_rate(card, source, answers):
    if source == "human":
        record = card["human"]["detection"]
        correct = record["human_sum"] / record["human_trials"]
        return correct if card["condition"] == "J" else 1 - correct
    return int(answers[source][card["item"], "detection"] == "yes")


def percentage(value):
    return "N/A" if value is None else f"{value:.1%}"


def plot_surprisal(cards, answers, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.9), sharex=True, layout="constrained")
    fig.suptitle("How final-word surprisal relates to humor judgments", fontsize=16)
    for column, (condition, label) in enumerate(CONDITIONS.items()):
        subset = sorted((c for c in cards if c["condition"] == condition),
                        key=lambda c: (c["surprisal"], c["item"]))
        midpoint = len(subset) // 2
        bins = (subset[:midpoint], subset[midpoint:])
        for row_index, measure in enumerate((yes_rate, rating)):
            ax = axes[row_index, column]
            for source, (name, color, marker) in SERIES.items():
                values = [mean_available(measure(card, source, answers) for card in group) for group in bins]
                ax.plot((0, 1), values, color=color, marker=marker, label=name,
                        linestyle="--" if source == "human" else "-")
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25)
        axes[0, column].set_title(label)
        axes[0, column].set_ylim(-0.05, 1.05)
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1, column].set_ylim(0.8, 5.2)
        axes[1, column].set_yticks(range(1, 6))
        axes[1, column].set_xticks((0, 1), [f"{name}\n({len(group)} items)" for name, group in
                                             zip(("Lower surprisal", "Higher surprisal"), bins)])
    axes[0, 0].set_ylabel("Classified as a joke")
    axes[1, 0].set_ylabel("Mean funniness (1–5)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output / "final-word-surprisal.png", dpi=180)
    plt.close(fig)


def plot_comprehension(scores, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.45), sharey=True, layout="constrained")
    fig.suptitle("Comprehension by sentence type", fontsize=16)
    for ax, (condition, title) in zip(axes, CONDITIONS.items()):
        for offset, (source, (name, color, _)) in zip((-0.3, -0.1, 0.1, 0.3), SERIES.items()):
            values = [scores[("comprehension", condition, source)][key] for key in METRICS]
            bars = ax.bar([i + offset for i in range(3)], [v or 0 for v in values], width=0.18,
                          color=color, label=name)
            labels = ["100%" if value == 1 else percentage(value) for value in values]
            ax.bar_label(bars, labels=labels, fontsize=7, padding=3)
        ax.set_xticks(range(3), ("Precision", "Recall", "F1"))
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f"{title} · 160 items")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output / "comprehension.png", dpi=180)
    plt.close(fig)


def calculate_scores(cards, answers):
    groups = {
        ("detection", "both"): cards,
        ("comprehension", "J"): [c for c in cards if c["condition"] == "J"],
        ("comprehension", "S"): [c for c in cards if c["condition"] == "S"],
    }
    scores = {}
    intervals = {}
    rng = Random(20261223)
    pair_ids = sorted({c["pair"] for c in cards})
    # Use the same draws for all sources, tasks, and conditions.
    draws = [Counter(rng.choices(pair_ids, k=len(pair_ids))) for _ in range(2000)]
    for (task, group), subset in groups.items():
        counts = {source: {pair: [0, 0, 0] for pair in pair_ids} for source in SERIES}
        for card in subset:
            pair = card["pair"]
            for source in SERIES:
                for i, count in enumerate(tally(card, task, source, answers)):
                    counts[source][pair][i] += count
        for source, per_pair in counts.items():
            scores[task, group, source] = metrics(tuple(map(sum, zip(*per_pair.values()))))
        differences = {source: [] for source in answers}
        for draw in draws:
            f1 = {}
            for source, per_pair in counts.items():
                total = [0, 0, 0]
                for pair, weight in draw.items():
                    for i, count in enumerate(per_pair[pair]):
                        total[i] += count * weight
                f1[source] = metrics(total)["f1"]
            for source in answers:
                if f1[source] is not None and f1["human"] is not None:
                    differences[source].append(f1[source] - f1["human"])
        for source, samples in differences.items():
            samples.sort()
            if samples:
                intervals[task, group, source] = (samples[int(len(samples) * .025)],
                                             samples[int(len(samples) * .975)])
    return scores, intervals


def write_csv(output, scores, intervals):
    with (output / "turing-jest-scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("task", "condition", "model_or_baseline", *METRICS,
                         "f1_vs_people", "f1_difference_ci_lower", "f1_difference_ci_upper"))
        for (task, group, source), values in scores.items():
            interval = intervals.get((task, group, source))
            human = scores[task, group, "human"]["f1"]
            writer.writerow((task, CONDITIONS.get(group, "Jokes and straight controls"), SERIES[source][0],
                             *(values[key] for key in METRICS),
                             values["f1"] - human if source != "human" and values["f1"] is not None else "",
                             *(interval or ("", ""))))


def failure_examples(task, cases, cards, answers):
    examples = cases[task]
    if len(examples) != 2:
        raise ValueError(f"Expected two {task} examples")
    titles = {
        "detection": ("Sentence", "Benchmark", "Model judgments", "People agreeing with benchmark"),
        "appreciation": ("Sentence", "Model ratings out of 5", "Human mean out of 5"),
        "comprehension": ("Sentence", "Probe", "Benchmark", "Model judgments", "People agreeing with benchmark"),
    }
    header = "| " + " | ".join(titles[task]) + " |"
    lines = ["### Where models and people diverged", "", "Examples are paraphrased.", "", header,
             "| " + " | ".join("---" for _ in titles[task]) + " |"]
    for example in examples:
        item = example["item"]
        card = cards[item]
        record = card["human"][task]
        verdicts = {source: answers[source][item, task] for source in SERIES if source != "human"}
        if task == "detection":
            gold = "yes" if card["condition"] == "J" else "no"
            benchmark = "Joke" if gold == "yes" else "Straight control"
            rendered = {source: ("Abstained" if answer is None else "Joke" if answer == "yes" else "Nonjoke")
                        for source, answer in verdicts.items()}
        else:
            gold = card["gold"]
            benchmark = gold.capitalize()
            rendered = {source: answer.capitalize() if answer is not None else "Abstained"
                        for source, answer in verdicts.items()}
        model_text = ", ".join(f"{name.split()[0]} {rendered[source]}" for source, (name, _, _) in SERIES.items()
                               if source in rendered)
        agreement = f"{record['human_sum']}/{record['human_trials']}"
        sentence = example["sentence"]
        if task == "appreciation":
            human_mean = record["human_sum"] / record["human_trials"]
            if max((abs(int(answer) - human_mean) for answer in verdicts.values() if answer is not None), default=0) < 1.5:
                raise ValueError(f"Appreciation example {item} shows only small disagreement")
            row = (sentence, model_text, f"{human_mean:.2f} ({record['human_trials']} ratings)")
        else:
            if all(answer == gold for answer in verdicts.values()):
                raise ValueError(f"Example {item} has no wrong {task} responses")
            if task == "detection":
                row = (sentence, benchmark, model_text, agreement)
            else:
                row = (sentence, example["probe"], benchmark, model_text, agreement)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(output, scores, answers, cards, cases, protocol):
    lookup = {card["item"]: card for card in cards}
    trials = {task: sum(c["human"][task]["human_trials"] for c in cards) for task in TASKS}
    model_names = [SERIES[key][0] for key in SERIES if key in answers]
    detection_rows = []
    appreciation_rows = []
    human_ratings = [rating(card, "human", answers) for card in cards]
    coverage_rows = []
    for source, (name, _, _) in SERIES.items():
        values = scores["detection", "both", source]
        detection_rows.append(f"| {name} | " + " | ".join(percentage(values[key]) for key in METRICS) + " |")
        all_ratings = [rating(card, source, answers) for card in cards]
        matched = [(model, human) for model, human in zip(all_ratings, human_ratings) if model is not None]
        corr = None
        if source != "human" and matched and all(len(set(values)) > 1 for values in zip(*matched)):
            corr = correlation(*zip(*matched))
        avg = [mean_available(value for card, value in zip(cards, all_ratings) if card["condition"] == condition)
               for condition in CONDITIONS]
        display = [f"{value:.2f}" if value is not None else "—" for value in (*avg, mean_available(all_ratings), corr)]
        appreciation_rows.append(f"| {name} | " + " | ".join(display) + " |")
        if source != "human":
            valid = [sum(answers[source][card["item"], task] is not None for card in cards) for task in TASKS]
            coverage_rows.append(f"| {name} | " + " | ".join(f"{count}/320" for count in valid) + " |")
    detection = "\n".join(detection_rows)
    appreciation = "\n".join(appreciation_rows)
    coverage = "\n".join(coverage_rows)
    prompt_labels = {"detection": "Joke detection", "appreciation": "Appreciation", "comprehension": "Comprehension"}
    prompts = "\n\n".join(f"### {prompt_labels[task]} prompt\n\n```text\n"
                           + "\n".join(line.rstrip() for line in protocol["templates"][task].splitlines()) + "\n```"
                           for task in TASKS)
    text = f"""# Turing Jest leaderboard

{', '.join(model_names[:-1])}, and {model_names[-1]} were evaluated on the same **320 items per task**. The set contains 160 jokes and their 160 matched straight controls. Each model was evaluated on 960 item–task combinations.

## Joke detection

The positive class is **joke**. The human baseline pools {trials['detection']:,} released responses.

| Model or baseline | Precision | Recall | F1 |
|---|---:|---:|---:|
{detection}

{failure_examples('detection', cases, lookup, answers)}

## How final-word surprisal relates to humor judgments

![Joke classifications and mean funniness for lower and higher final-word surprisal](final-word-surprisal.png)

The plot splits jokes and straight controls separately at the midpoint of the study’s final-word surprisal values. Each point averages 80 items. The human points average per-item response rates or mean ratings.

## Appreciation

The human baseline uses {trials['appreciation']:,} ratings. Mean scores and correlations use one value per item. Pearson r compares each model’s valid ratings with the corresponding human item means.

| Model or baseline | Jokes (1–5) | Straight controls (1–5) | All items (1–5) | Pearson r |
|---|---:|---:|---:|---:|
{appreciation}

Funniness is subjective. The examples show large differences between model ratings and the human mean.

{failure_examples('appreciation', cases, lookup, answers)}

## Comprehension

![Precision, recall, and F1 for jokes and straight controls, compared across three models and people](comprehension.png)

The positive class is **yes**, meaning the first sentence implies the probe. The human baseline pools {trials['comprehension']:,} released responses.

{failure_examples('comprehension', cases, lookup, answers)}

These probes illustrate how the benchmark and human readers can accept an implied meaning that all three models reject.

## Method

- All three model APIs received the same task wording and answer choices. Each evaluation used a fresh zero-shot request and scored the generated answer.
- Detection and comprehension accept Yes or No. Appreciation accepts one rating from 1 to 5. Human classification metrics pool observed responses.
- When a model still gave no valid answer after retries, the run recorded an abstention. In the binary tasks, an abstention predicts no positive and counts as a false negative on a positive item. Appreciation means and correlations use valid ratings.

| Model | Valid detection answers | Valid appreciation ratings | Valid comprehension answers |
|---|---:|---:|---:|
{coverage}

- The [score CSV](turing-jest-scores.csv) includes 95% percentile bootstrap intervals for model-minus-human F1. Each replicate resamples matched joke and straight-control pairs and keeps the recorded human responses attached to their items.
- The study supplies the item labels, human responses, and final-word surprisal values. [Turing Jest paper](https://doi.org/10.1111/cogs.70066) · [Study data and notebooks](https://github.com/seantrott/humor_llms/tree/{protocol['revision']})

### Model settings

| Model ID | API | Reasoning or thinking | Temperature | Output token parameter |
|---|---|---|---|---|
| `gemini-4-carbon` | Google Gemini `generateContent` | `thinkingConfig.thinkingLevel = LOW` | Omitted | `maxOutputTokens` |
| `gpt-6.2-astra` | OpenAI Responses | `reasoning.effort = low` | Omitted | `max_output_tokens` |
| `claude-fable-5-2` | Anthropic Messages | `output_config.effort = low` | Omitted | `max_tokens` |

The requests also omitted `top_p`, `top_k`, and random seed settings. Sampling behavior followed each API's defaults. Each output limit started at {protocol['output_tokens']['default']:,} tokens and rose to {protocol['output_tokens']['retry_after_token_limit']:,} on retry after a token-limit stop. OpenAI requests set `store = false`.

### Prompts used

The runner filled in `{{sentence}}` and, for comprehension, `{{probe}}` with benchmark text.

{prompts}
"""
    (output / "report.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cards, templates = load_inputs(args.data)
    protocol = json.loads((args.results / "protocol.json").read_text())
    if templates != protocol["templates"]:
        raise ValueError("Recorded prompts and report source do not match")
    for filename, expected in protocol["files"].items():
        if hashlib.sha256((args.data / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Released benchmark input has changed: {filename}")
    answers = load_answers(args.results, protocol, cards)
    cases = json.loads(args.examples.read_text())
    scores, intervals = calculate_scores(cards, answers)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_surprisal(cards, answers, args.output)
    plot_comprehension(scores, args.output)
    write_csv(args.output, scores, intervals)
    write_report(args.output, scores, answers, cards, cases, protocol)


if __name__ == "__main__":
    main()
