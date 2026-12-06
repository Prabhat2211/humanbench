"""Verify the released Turing Jest comprehension baseline from two local CSVs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def item_key(sentence, probe):
    return tuple(value.strip().removesuffix(".") for value in (sentence, probe))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stimuli_csv", type=Path)
    parser.add_argument("human_csv", type=Path)
    args = parser.parse_args()

    stimuli = {}
    for row in read_rows(args.stimuli_csv):
        key = item_key(row["Sentence"], row["Answer"])
        if key in stimuli:
            parser.exit(1, "Duplicate stimulus key\n")
        stimuli[key] = (row["Condition"], row["Correct"].lower())

    conditions = {"expected": "E", "joke": "J", "straight": "S"}
    groups = defaultdict(list)
    for row in read_rows(args.human_csv):
        condition = row["StimType"]
        if condition == "catch":
            continue
        key = item_key(row["Sentence"], row["ComprehensionQuestion"])
        answer = row["CorrectAnswer"].lower()
        response = row["Response"].lower()
        recorded = int(row["Match"])
        if stimuli.get(key) != (conditions.get(condition), answer):
            parser.exit(1, f"Unmatched trial or conflicting label in {condition}\n")
        if response not in {"yes", "no"} or int(response == answer) != recorded:
            parser.exit(1, f"Conflicting recorded score in {condition}\n")
        groups[condition].append((row["ParticipantID"], recorded, key))

    for condition in conditions:
        trials = groups[condition]
        if not trials:
            parser.exit(1, f"No trials in {condition}\n")
        count = len(trials)
        correct = sum(score for _, score, _ in trials)
        participants = len({participant for participant, _, _ in trials})
        items = len({key for _, _, key in trials})
        print(f"{condition}: {correct}/{count} ({correct / count:.2%}), "
              f"{participants} participants, {items} items")


if __name__ == "__main__":
    main()
