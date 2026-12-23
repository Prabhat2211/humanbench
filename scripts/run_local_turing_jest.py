"""Run a local 30-item Turing Jest pilot from the authors' released data."""

import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, correlation, StatisticsError

def notebook_sources(path):
    return ["".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]]


def prefix(sources, variable):
    for source in sources:
        if source.startswith(variable + " ="):
            assignment = ast.parse(source.splitlines()[0]).body[0]
            return ast.literal_eval(assignment.value)
    raise ValueError(f"Could not find {variable}")


def comprehension_prefix(notebook_cells):
    for cell in notebook_cells:
        source = "".join(cell["source"])
        if "print(instructions0shot)" in source:
            lines = next(output["text"] for output in cell["outputs"] if output.get("name") == "stdout")
            # print() adds the final newline to the original instructions file.
            return "".join(lines).removesuffix("\n")
    raise ValueError("No zero-shot comprehension instructions in notebook")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def canonical(text):
    return text.strip().removesuffix(".")


def score_choices(model, tokenizer, prompt, options):
    import mlx.core as mx

    prompt_ids = tokenizer.encode(prompt)
    scores = {}
    for option in options:
        ids = tokenizer.encode(prompt + " " + option)
        if ids[:len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
            raise ValueError(f"Tokenizer did not preserve the answer boundary for {option!r}")
        logits = model(mx.array([ids[:-1]]))[0, len(prompt_ids)-1:]
        targets = mx.array(ids[len(prompt_ids):])
        answer_logits = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
        scores[option] = (answer_logits - mx.logsumexp(logits.astype(mx.float32), axis=-1)).sum().item()
    return dict(answer=max(scores, key=scores.get), log_probabilities=scores)


def select(rows):
    result = []
    for condition in ("J", "S", "E"):
        for answer in ("yes", "no"):
            pool = [r for r in rows if r["Condition"] == condition and r["Correct"] == answer]
            pool.sort(key=lambda r: hashlib.sha256(
                f"humanbench-pilot-v1:{r['Exp Code']}".encode()
            ).digest())
            result.extend(pool[:5])
    if len(result) != 30:
        raise ValueError("The expected pilot strata are incomplete")
    return result


def summarize(rows):
    def accuracy(task, subset, gold):
        model = mean(r[task]["answer"].lower() == gold(r) for r in subset)
        humans = [v for r in subset for v in r[task]["human"]]
        return dict(model_accuracy=model, human_accuracy=mean(humans), items=len(subset), human_trials=len(humans))

    def appreciation(subset):
        model = [int(r["appreciation"]["answer"]) for r in subset]
        human = [mean(r["appreciation"]["human"]) for r in subset]
        try:
            pearson = correlation(model, human)
        except StatisticsError:
            pearson = None
        return dict(model_mean=mean(model), human_item_mean=mean(human), pearson=pearson)

    return {
        "detection": accuracy("detection", [r for r in rows if r["condition"] != "E"],
                              lambda r: "yes" if r["condition"] == "J" else "no"),
        "comprehension": accuracy("comprehension", rows, lambda r: r["gold"]),
        "appreciation": appreciation(rows),
    }


def binary_metrics(rows, task, is_positive):
    """Score model decisions and human judgments against the same labels."""
    counts = {name: dict(tp=0, fp=0, fn=0, tn=0)
              for name in ("model_items", "model_trial_weighted", "human")}
    for row in rows:
        record = row[task]
        positive = is_positive(row)
        predicted_positive = record["answer"].lower() == "yes"
        trials, human_correct = record["human_trials"], record["human_sum"]
        correct_key, incorrect_key = ("tp", "fn") if positive else ("tn", "fp")
        model_key = correct_key if predicted_positive == positive else incorrect_key
        counts["model_items"][model_key] += 1
        counts["model_trial_weighted"][model_key] += trials
        counts["human"][correct_key] += human_correct
        counts["human"][incorrect_key] += trials - human_correct
    for row in counts.values():
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        row["precision"] = tp / (tp + fp) if tp + fp else None
        row["recall"] = tp / (tp + fn) if tp + fn else None
        row["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return counts


def detection_metrics(rows):
    controls = [row for row in rows if row["condition"] in ("J", "S")]
    return binary_metrics(controls, "detection", lambda row: row["condition"] == "J")


def comprehension_metrics(rows):
    controls = [row for row in rows if row["condition"] in ("J", "S")]
    subsets = {
        "jokes_and_straight": controls,
        "jokes": [row for row in controls if row["condition"] == "J"],
        "straight": [row for row in controls if row["condition"] == "S"],
    }
    return {name: binary_metrics(subset, "comprehension", lambda row: row["gold"] == "yes")
            for name, subset in subsets.items()}


def main():
    from mlx_lm import load

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = args.data
    classification = notebook_sources(data / "humor_classification.ipynb")
    comprehension = json.loads((data / "humor_comprehension.ipynb").read_text())["cells"]
    detect = prefix(classification, "INSTRUCTIONS_CLASSIFICATION")
    appreciate = prefix(classification, "INSTRUCTIONS_APPRECIATION")
    understand = comprehension_prefix(comprehension)
    study1 = defaultdict(list)
    for row in read_csv(data / "JokeFunniness_data_153Subs.csv"):
        study1[(row["Spreadsheet..Last_Event_Code"], canonical(row["Sentence"]))].append(row)
    study2 = defaultdict(list)
    for row in read_csv(data / "comprehension_cleaned_final.csv"):
        if row["StimType"] != "catch":
            study2[canonical(row["Sentence"]), canonical(row["ComprehensionQuestion"])].append(int(row["Match"]))
    model, tokenizer = load(str(args.model))
    rows = []
    for item in select(read_csv(data / "coulson_stimuli.csv")):
        sentence, probe, code = item["Sentence"], item["Answer"], item["Exp Code"]
        first, second = study1[code, canonical(sentence)], study2[canonical(sentence), canonical(probe)]
        if not first or not second:
            raise ValueError(f"Missing human data for {code}")
        prompts = {
            "detection": f"{detect}\n\nIs this statement a joke?\n\n{sentence}\n\nAnswer:",
            "appreciation": (
                f"{appreciate}\n\nOn a scale of 1 to 5, how funny do you think this statement is? "
                "The scale is 1 (Not Funny), 2 (Somewhat Funny), 3 (Moderately Funny), 4 (Funny), "
                f"and Very Funny (5).\n\n{sentence}\n\nAnswer:"
            ),
            "comprehension": f"{understand}\n\nSentence 1: {sentence}\n\nSentence 2: {probe}\n\nAnswer:",
        }
        outcomes = {task: score_choices(model, tokenizer, prompt,
                    ("1", "2", "3", "4", "5") if task == "appreciation" else ("Yes", "No"))
                    for task, prompt in prompts.items()}
        outcomes["detection"]["human"] = [int(r["IsJokeResponseCorrect"]) for r in first]
        outcomes["appreciation"]["human"] = [int(r["ResponseFunny"]) for r in first]
        outcomes["comprehension"]["human"] = second
        rows.append(dict(item=code, condition=item["Condition"], gold=item["Correct"], **outcomes))
        print(f"{len(rows)}/30 items scored", flush=True)
    summary = summarize(rows)
    for row in rows:
        for task in ("detection", "appreciation", "comprehension"):
            human = row[task].pop("human")
            row[task].update(human_trials=len(human), human_sum=sum(human))
    summary["detection"]["joke_vs_straight"] = detection_metrics(rows)
    summary["comprehension"]["yes_classification"] = comprehension_metrics(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model.parent.parent.name.removeprefix("models--").replace("--", "/"),
                                       "revision": args.model.name, "upstream_revision": "a1c4fceae24b20976a13c4b2584d0834cc728e12",
                                       "summary": summary, "items": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
