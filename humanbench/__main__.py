"""CLI for reusable yes/no evaluations and the published Turing Jest study."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from . import baseline, full, providers, report, turing_jest
from .runner import evaluate_case


def run_cases(args):
    raw = args.dataset.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = set()
    for case in cases:
        identifier = case.get("item_id")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Every item needs a unique nonempty string item_id")
        if case.get("gold") not in ("yes", "no") or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"Invalid prompt or gold label for {identifier}")
        ids.add(identifier)
    if not cases:
        raise ValueError("Dataset is empty")
    key = providers.MODELS[args.provider][0]
    credential = providers.load_credentials(Path(".env")).get(key) or os.environ.get(key)
    if not credential:
        raise ValueError(f"Missing {key}")
    digest = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.output.open("x", buffering=1) as stream:
        for case in cases:
            metadata = dict(item_id=case["item_id"], gold=case["gold"], requested_model=args.model,
                            provider=args.provider, dataset_sha256=digest)
            row = evaluate_case(args.provider, args.model, credential, case["prompt"], metadata)
            stream.write(json.dumps(row) + "\n")
            errors += row["status"] != "scored"
    print(f"{len(cases)-errors}/{len(cases)} scorable answers in {args.output}")
    return int(bool(errors))


def main():
    commands = {"check": providers, "pilot": turing_jest, "full": full,
                "baseline": baseline, "report": report}
    parser = argparse.ArgumentParser(prog="python -m humanbench")
    parser.add_argument("command", choices=["run", *commands])
    args = parser.parse_args(sys.argv[1:2])
    if args.command != "run":
        sys.argv = [f"humanbench {args.command}", *sys.argv[2:]]
        if args.command in ("full", "report"):
            command = argparse.ArgumentParser(prog=sys.argv[0], description=commands[args.command].__doc__)
            command.add_argument("--results", type=Path, default=Path("results"))
            if args.command == "report":
                command.add_argument("--output", type=Path, default=report.OUT)
                options = command.parse_args()
                return report.main(options.results, options.output)
            return full.main(command.parse_args().results)
        return commands[args.command].main()
    run = argparse.ArgumentParser(prog="humanbench run")
    run.add_argument("dataset", type=Path)
    run.add_argument("--provider", choices=providers.MODELS, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--output", type=Path, required=True)
    return run_cases(run.parse_args(sys.argv[2:]))


if __name__ == "__main__":
    raise SystemExit(main())
