"""Run a fixed, 30-item Turing Jest comprehension pilot on GPT-6.2 Sol."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from .providers import MODELS, OUTPUT_LIMIT, build_request, load_credentials, unpack
from .baseline import item_key
from .runner import evaluate_case

SOURCE = "https://raw.githubusercontent.com/seantrott/humor_llms/main/"
STIMULI = ("data/raw/coulson_stimuli.csv", "35ef8e69a3a7b79fe4c33837c1f37c8fc3b8e226")
HUMAN = ("data/processed/human_data/comprehension_cleaned_final.csv",
         "19b110804832390f44cf540215c61e5b6cc5b6b8")
PROMPT = (
    "Read the statement and the proposed implication. Does the statement imply "
    "the proposed implication? Answer only yes or no.\n\n"
    "Statement: {sentence}\nProposed implication: {probe}"
)
CONDITIONS = {"J": "joke", "S": "straight", "E": "expected"}


def pinned_rows(source):
    path, expected_blob = source
    with urlopen(SOURCE + path, timeout=20) as response:
        data = response.read()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != expected_blob:
        raise ValueError(f"Source changed: {path}")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def select_items(stimuli):
    selected = []
    for condition in CONDITIONS:
        for answer in ("yes", "no"):
            pool = [row for row in stimuli
                    if row["Condition"] == condition and row["Correct"] == answer]
            if len(pool) < 5:
                raise ValueError(f"Insufficient items in {condition}/{answer}")
            pool.sort(key=lambda row: hashlib.sha256(
                f"humanbench-pilot-v1:{row['Exp Code']}".encode()
            ).digest())
            selected.extend(pool[:5])
    return selected


def evaluate(model, credential, row, human, provider="openai"):
    sentence, probe = row["Sentence"], row["Answer"]
    label = row["Correct"]
    result = {
        "item_id": row["Exp Code"],
        "condition": CONDITIONS[row["Condition"]],
        "gold": label,
        "human_trials": len(human),
        "human_correct": sum(human),
    }
    prompt = PROMPT.format(sentence=sentence, probe=probe)
    return evaluate_case(provider, model, credential, prompt, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    key, model = MODELS["openai"]
    credential = load_credentials(Path(".env")).get(key) or os.environ.get(key)
    if not credential:
        parser.error("OPENAI_API_KEY is missing")
    if args.output.exists():
        parser.error("output already exists")

    selected = select_items(pinned_rows(STIMULI))
    human_scores = defaultdict(list)
    for trial in pinned_rows(HUMAN):
        if trial["StimType"] != "catch":
            key = item_key(trial["Sentence"], trial["ComprehensionQuestion"])
            human_scores[key].append(int(trial["Match"]))

    inputs = [(row, human_scores[item_key(row["Sentence"], row["Answer"])]) for row in selected]
    if not all(scores for _, scores in inputs):
        raise ValueError("A selected item has no matched human trials")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda item: evaluate(model, credential, *item), inputs))
        manifest = {
            "protocol": "humanbench-turing-jest-pilot-v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_blobs": dict([STIMULI, HUMAN]),
            "requested_model": model,
            "reasoning_effort": "low",
            "max_output_tokens": OUTPUT_LIMIT,
            "prompt_template": PROMPT,
            "results": results,
        }
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    scored = sum(row["status"] == "scored" for row in results)
    print(f"Scored {scored} of {len(results)} items. Results saved to {args.output}.")
    return int(scored != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
