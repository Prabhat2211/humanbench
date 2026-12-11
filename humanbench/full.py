"""Run and resume the 400-item, three-provider Turing Jest comparison."""
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .turing_jest import (HUMAN, STIMULI, MODELS, PROMPT, OUTPUT_LIMIT,
                         evaluate, item_key, load_credentials, pinned_rows)

STUDY_MODELS = {**{provider: model for provider, (_, model) in MODELS.items()},
                "openai": "gpt-6.2-astra"}
SCORING_VERSION = "binary-v1"
TERMINAL = {"scored", "invalid_answer"}
MODEL_MISMATCH = "model_mismatch"
WORKERS = 6
LEGACY_FIELDS = {"prompt", "output_token_cap", "effort", "dataset_blobs"}
LEGACY_DIGEST = "94338012adcda642706ccd21fd7d6d8dc28593f3aef655e1c5d56ed64772eca1"
LEGACY_MODELS = {"openai": "gpt-6.2-astra", "anthropic": "claude-fable-5-2",
                 "gemini": "gemini-4-carbon"}


@contextmanager
def run_lock(directory):
    # A directory lock leaves no stale lock file after a crash.
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is writing {directory}") from error
        yield
    finally:
        os.close(fd)


def protocol():
    return dict(prompt=PROMPT, output_token_cap=OUTPUT_LIMIT, effort="low",
                dataset_blobs=dict([HUMAN, STIMULI]), models=STUDY_MODELS,
                scoring_version=SCORING_VERSION)


def validate_protocol(path):
    if not path.exists():
        if any(path.parent.glob("*.jsonl")):
            raise ValueError(f"Missing protocol for existing results in {path.parent}")
        return False

    parse_protocol(path.read_bytes(), path)
    return True


def parse_protocol(content, path):
    expected = protocol()
    saved = json.loads(content)
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid saved protocol in {path}")
    digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
    if saved.keys() == LEGACY_FIELDS and digest == LEGACY_DIGEST:
        saved.update(models=LEGACY_MODELS, scoring_version="binary-v1")
    changed = [field for field in sorted(expected.keys() | saved.keys())
               if expected.get(field) != saved.get(field) or field not in expected or field not in saved]
    if changed:
        raise ValueError(f"Changed protocol fields in {path}: "
                         f"{', '.join(changed)}. Use a fresh output directory.")
    return saved


def classify_model(result, expected_model):
    if result["status"] in TERMINAL and result.get("model") != expected_model:
        return {**result, "status": MODEL_MISMATCH, "attempt_status": result["status"]}
    return result


def run_provider(provider, inputs, credential, path):
    model = STUDY_MODELS[provider]
    if path.exists():
        with path.open() as stream:
            previous = {row["item_id"]: classify_model(row, model)
                        for line in stream if (row := json.loads(line))}
    else:
        previous = {}
    expected = {row["Exp Code"] for row, _ in inputs}
    if previous.keys() - expected:
        raise ValueError(f"{model}: saved results contain unknown items")
    pending = iter((row, human) for row, human in inputs
                   if previous.get(row["Exp Code"], {}).get("status") not in TERMINAL)

    def call(pair):
        result = evaluate(model, credential, *pair, provider)
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
        return classify_model(result, model)

    if credential:
        with path.open("a", buffering=1) as stream, ThreadPoolExecutor(max_workers=WORKERS) as pool:
            active = {pool.submit(call, pair) for _, pair in zip(range(WORKERS), pending)}
            stopped = False
            while active:
                completed, active = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    result = future.result()
                    stream.write(json.dumps(result) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    previous[result["item_id"]] = result
                    if result["status"] == MODEL_MISMATCH and not stopped:
                        print(f"{model}: provider returned {result.get('model')!r}. "
                              "Draining in-flight requests.", file=sys.stderr, flush=True)
                    stopped |= (result["status"] == MODEL_MISMATCH
                                or result.get("quota_exhausted", False)
                                or result.get("http_status") in {401, 403})
                if not stopped:
                    for _, pair in zip(range(WORKERS - len(active)), pending):
                        active.add(pool.submit(call, pair))
    statuses = Counter(r["status"] for r in previous.values())
    unresolved = len(expected) - sum(statuses[s] for s in TERMINAL)
    reason = " (missing API key)" if unresolved and not credential else ""
    print(f"{model}: {statuses['scored']} scored, {statuses['invalid_answer']} invalid, "
          f"{unresolved} unresolved{reason}", flush=True)
    return unresolved


def main(directory=Path("results")):
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with run_lock(directory):
            manifest = directory / "full-protocol.json"
            exists = validate_protocol(manifest)
            rows = pinned_rows(STIMULI)
            humans = defaultdict(list)
            for trial in pinned_rows(HUMAN):
                if trial["StimType"] != "catch":
                    humans[item_key(trial["Sentence"], trial["ComprehensionQuestion"])].append(int(trial["Match"]))
            inputs = [(row, humans[item_key(row["Sentence"], row["Answer"])]) for row in rows]
            if (len(rows) != 400 or len({r["Exp Code"] for r in rows}) != 400
                    or not all(h for _, h in inputs) or sum(len(h) for _, h in inputs) != 9480):
                raise ValueError("Unexpected Turing Jest item or human trial counts")
            if not exists:
                temporary = manifest.with_suffix(".tmp")
                temporary.write_text(json.dumps(protocol(), indent=2) + "\n")
                temporary.replace(manifest)
            keys = load_credentials(Path(".env"))

            def run(provider):
                key = MODELS[provider][0]
                return run_provider(provider, inputs, keys.get(key) or os.environ.get(key),
                                    directory / (STUDY_MODELS[provider] + ".jsonl"))

            with ThreadPoolExecutor(max_workers=len(STUDY_MODELS)) as pool:
                return int(sum(pool.map(run, STUDY_MODELS)) > 0)
    except (OSError, ValueError) as error:
        print(f"Full study: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
