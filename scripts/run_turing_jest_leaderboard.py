"""Run the three-provider Turing Jest smoke test or resume the full study."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from humanbench.full import STUDY_MODELS, run_lock
from humanbench.providers import MODELS, OUTPUT_LIMIT, build_request, load_credentials, unpack
from scripts.run_local_turing_jest import canonical, comprehension_prefix, notebook_sources, prefix, read_csv

TASKS = ("detection", "appreciation", "comprehension")
CHOICES = {"detection": ("yes", "no"), "appreciation": tuple("12345"), "comprehension": ("yes", "no")}
REVISION = "a1c4fceae24b20976a13c4b2584d0834cc728e12"
RETRY_OUTPUT_LIMIT = 2048
TOKEN_LIMIT_STOPS = {"max_tokens", "max_output_tokens", "MAX_TOKENS"}


def load_inputs(data):
    classification = notebook_sources(data / "humor_classification.ipynb")
    comprehension = json.loads((data / "humor_comprehension.ipynb").read_text())["cells"]
    detect = prefix(classification, "INSTRUCTIONS_CLASSIFICATION")
    appreciate = prefix(classification, "INSTRUCTIONS_APPRECIATION")
    understand = comprehension_prefix(comprehension)
    templates = {
        "detection": f"{detect}\n\nIs this statement a joke?\n\n{{sentence}}\n\nRespond with only Yes or No.\n\nAnswer:",
        "appreciation": (
            f"{appreciate}\n\nOn a scale of 1 to 5, how funny do you think this statement is? "
            "The scale is 1 (Not Funny), 2 (Somewhat Funny), 3 (Moderately Funny), 4 (Funny), "
            "and Very Funny (5).\n\n{sentence}\n\nRespond with one number from 1 to 5.\n\nAnswer:"
        ),
        "comprehension": (
            f"{understand}\n\nSentence 1: {{sentence}}\n\nSentence 2: {{probe}}"
            "\n\nRespond with only Yes or No.\n\nAnswer:"
        ),
    }
    study1 = defaultdict(list)
    for row in read_csv(data / "JokeFunniness_data_153Subs.csv"):
        study1[row["Spreadsheet..Last_Event_Code"], canonical(row["Sentence"])].append(row)
    study2 = defaultdict(list)
    for row in read_csv(data / "comprehension_cleaned_final.csv"):
        if row["StimType"] != "catch":
            study2[canonical(row["Sentence"]), canonical(row["ComprehensionQuestion"])].append(int(row["Match"]))
    cards = []
    pairs = defaultdict(list)
    for row in read_csv(data / "coulson_stimuli.csv"):
        condition = row["Condition"]
        if condition not in ("J", "S"):
            continue
        code, sentence, probe = row["Exp Code"], row["Sentence"], row["Answer"]
        first = study1[code, canonical(sentence)]
        second = study2[canonical(sentence), canonical(probe)]
        if not first or not second or row["Correct"] not in ("yes", "no"):
            raise ValueError(f"Missing human responses or gold label for {code}")
        pair = int(row["Group Number"])
        values = (("detection", [int(r["IsJokeResponseCorrect"]) for r in first]),
                  ("appreciation", [int(r["ResponseFunny"]) for r in first]),
                  ("comprehension", second))
        card = dict(item=code, pair=pair, condition=condition, gold=row["Correct"], sentence=sentence.strip(), frame=row["First Five Words"],
                    probe=probe.strip(), surprisal=float(first[0]["Spreadsheet..Surprisal"]))
        card["human"] = {task: dict(human_trials=len(responses), human_sum=sum(responses))
                         for task, responses in values}
        card["prompts"] = {task: template.format(sentence=sentence, probe=probe)
                           for task, template in templates.items()}
        pairs[pair].append(card)
    if len(pairs) != 160 or any(
        sorted(card["condition"] for card in pair) != ["J", "S"]
        or len({card["frame"] for card in pair}) != 1
        for pair in pairs.values()
    ):
        raise ValueError(f"Expected 160 matched joke/control pairs, found {len(pairs)} groups")
    pair_ids = sorted(pairs, key=lambda p: hashlib.sha256(f"humanbench-api-smoke-v1:{p}".encode()).digest())
    for pair_id in pair_ids:
        cards.extend(sorted(pairs[pair_id], key=lambda c: c["condition"]))
    smoke_strata = Counter((row["condition"], row["gold"]) for row in cards[:20])
    if len(smoke_strata) != 4 or min(smoke_strata.values()) < 2:
        raise ValueError(f"Smoke selection needs positive and negative probes: {smoke_strata}")
    return cards, templates


def request_answer(provider, model, credential, prompt, task, cap):
    request = build_request(provider, model, credential, prompt)
    if cap != OUTPUT_LIMIT:
        data = json.loads(request.data)
        if provider == "openai":
            data["max_output_tokens"] = cap
        elif provider == "anthropic":
            data["max_tokens"] = cap
        else:
            data["generationConfig"]["maxOutputTokens"] = cap
        request.data = json.dumps(data).encode()
    try:
        with urlopen(request, timeout=90) as response:
            version, answer, usage, complete, finish = unpack(provider, json.load(response))
    except HTTPError as error:
        with error:
            try:
                detail = json.load(error).get("error", {})
            except (ValueError, AttributeError, OSError):
                detail = {}
        code = detail.get("code") or detail.get("type") or detail.get("status")
        message = str(detail.get("message", "")).casefold()
        quota = code == "insufficient_quota" or any(
            hint in message for hint in ("limit: 0", "credit balance", "perday", "spending limit")
        )
        result = dict(status="http_error", http_status=error.code, provider_code=code, quota=quota)
        if error.code == 404:
            result["reason"] = "model or endpoint unavailable"
        if error.code == 429 and not quota:
            header = error.headers.get("Retry-After", "")
            result["retry_after"] = int(header) if header.isdecimal() else 0
        return result
    except (URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        return dict(status="connection_error", error_type=type(reason).__name__)
    except (KeyError, TypeError, ValueError, AttributeError):
        return dict(status="response_format_error")
    normalized = answer.strip().lower().removesuffix(".")
    result = dict(model=version, usage=usage, finish_reason=finish)
    if version and version != model:
        return dict(result, status="model_mismatch")
    if complete and normalized in CHOICES[task] and version == model:
        return dict(result, status="scored", answer=normalized)
    status = "invalid_answer" if version else "missing_model"
    return dict(result, status=status, reason="answer outside required choices" if complete else "incomplete response")


def run_provider(provider, cards, credential, directory, retries, workers, allow_abstentions=False):
    model = STUDY_MODELS[provider]
    path = directory / f"{provider}.jsonl"
    previous = {}
    capped = set()
    invalid_attempts = Counter()
    last_invalid = {}
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("finish_reason") in TOKEN_LIMIT_STOPS and record.get("output_token_cap", OUTPUT_LIMIT) == OUTPUT_LIMIT:
                capped.add((record["item"], record["task"]))
            key = (record["item"], record["task"])
            if record["status"] == "invalid_answer":
                invalid_attempts[key] += 1
                last_invalid[key] = record
            if record["status"] == "scored" or allow_abstentions and record["status"] == "abstained":
                if record["model"] != model:
                    raise ValueError(f"Saved model identity does not match {model}")
                previous[key] = record
    expected = {(card["item"], task) for card in cards for task in TASKS}
    already_abstained = [
        dict(record, status="abstained")
        for key, record in last_invalid.items()
        if allow_abstentions and key in expected and key not in previous
        and invalid_attempts[key] >= retries + 1
    ]
    for record in already_abstained:
        previous[record["item"], record["task"]] = record
    jobs = [(card, task) for card in cards for task in TASKS if (card["item"], task) not in previous]
    if not credential:
        print(f"{provider}: missing API key", flush=True)
        return False

    def call(job):
        card, task = job
        cap = RETRY_OUTPUT_LIMIT if (card["item"], task) in capped else OUTPUT_LIMIT
        return dict(request_answer(provider, model, credential, card["prompts"][task], task, cap),
                    output_token_cap=cap, item=card["item"], task=task,
                    timestamp=datetime.now(timezone.utc).isoformat())

    def fatal(record):
        return (record["status"] in ("model_mismatch", "missing_model")
                or record.get("http_status") in (400, 401, 402, 403, 404)
                or record.get("quota", False))

    print(f"{provider}: {len(jobs)} pending, {len(previous)} saved", flush=True)
    with path.open("a", buffering=1) as stream, ThreadPoolExecutor(max_workers=workers) as executor:
        for record in already_abstained:
            stream.write(json.dumps(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        for start in range(0, len(jobs), workers):
            batch = jobs[start:start + workers]
            pending = batch
            for attempt in range(retries + 1):
                results = list(executor.map(call, pending))
                errors = []
                for record in results:
                    key = (record["item"], record["task"])
                    if record["status"] == "invalid_answer":
                        invalid_attempts[key] += 1
                        if allow_abstentions and invalid_attempts[key] >= retries + 1:
                            record["status"] = "abstained"
                            print(f"{provider}: {key[0]}/{key[1]} abstained", flush=True)
                    stream.write(json.dumps(record) + "\n")
                    if record["status"] in ("scored", "abstained"):
                        previous[record["item"], record["task"]] = record
                    else:
                        errors.append(record)
                        if record.get("finish_reason") in TOKEN_LIMIT_STOPS:
                            capped.add((record["item"], record["task"]))
                        print(f"{provider}: {record['item']}/{record['task']} " +
                              json.dumps({k: v for k, v in record.items()
                                          if k not in {"item", "task", "usage", "timestamp"}}), flush=True)
                stream.flush()
                os.fsync(stream.fileno())
                if not errors:
                    break
                if any(map(fatal, errors)):
                    return False
                if attempt == retries:
                    return False
                missed = {(record["item"], record["task"]) for record in errors}
                pending = [(card, task) for card, task in pending if (card["item"], task) in missed]
                time.sleep(max([2 ** (attempt + 1)] + [r.get("retry_after", 0) for r in errors]))
            if (start + len(batch)) % 60 == 0:
                print(f"{provider}: {start + len(batch)}/{len(jobs)} new responses", flush=True)
    actual = sum((card["item"], task) in previous for card in cards for task in TASKS)
    abstained = sum(record["status"] == "abstained" for key, record in previous.items() if key in expected)
    print(f"{provider}: {actual - abstained} scored, {abstained} abstained of {len(expected)} expected", flush=True)
    return actual == len(cards) * len(TASKS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "smoke", "full"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("runs/turing-jest-leaderboard"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--provider", choices=tuple(STUDY_MODELS))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    data = args.data
    cards, templates = load_inputs(data)
    directory = args.results
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {
        "models": STUDY_MODELS,
        "templates": templates,
        "method": "zero-shot generated answer with fixed choices, low effort",
        "revision": REVISION,
        "output_tokens": {"default": OUTPUT_LIMIT, "retry_after_token_limit": RETRY_OUTPUT_LIMIT},
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data.iterdir())},
        "smoke_ids": [card["item"] for card in cards[:20]],
    }
    with run_lock(directory):
        manifest = directory / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError("Saved protocol differs from the requested run")
        if not manifest.exists():
            manifest.write_text(json.dumps(protocol, indent=2) + "\n")
        marker = directory / "smoke-passed"
        if args.stage == "full" and not marker.exists():
            parser.error("Run the 20-item smoke stage successfully first")
        count = {"probe": 1, "smoke": 20, "full": len(cards)}[args.stage]
        keys = load_credentials(args.env_file)
        print(f"{args.stage}: {count} items per model, separate requests for each task", flush=True)

        def run(provider):
            key = MODELS[provider][0]
            return run_provider(provider, cards[:count], keys.get(key) or os.environ.get(key),
                                directory, retries=2, workers=args.workers, allow_abstentions=args.stage == "full")
        with ThreadPoolExecutor(max_workers=len(STUDY_MODELS)) as executor:
            providers = [args.provider] if args.provider else STUDY_MODELS
            passed = all(list(executor.map(run, providers)))
        if passed and args.stage == "smoke" and args.provider is None:
            marker.touch()
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
