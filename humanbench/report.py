"""Verify completed run files and render a buildless report."""
import csv
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

from .full import parse_protocol

MODELS = {"gpt-6.2-astra":"GPT-6.2 Astra","claude-fable-5-2":"Claude Fable 5.2","gemini-4-carbon":"Gemini 4 Carbon"}
GROUPS = ["joke","straight","expected"]
OUT = Path("site/dist")
GROUP_TITLES = {"joke": "Jokes", "straight": "Straight counterparts", "expected": "Expected endings"}

# Paraphrases of selected items from the original shared comparison.
EXAMPLES = {
    "joke": [
        ("1076", "A long vacation on the sofa", "A man plans to spend his entire three-week vacation on the couch.", "Will he sleep a lot?"),
        ("2156", "What runs in the family", "A joke uses runny noses as an example of things that run in families.", "Does this suggest people catch colds from relatives?"),
        ("1157", "Catching someone in the act", "A joke puts a husband who catches his wife in the act on a trapeze.", "Does the joke imply his wife is having an affair?"),
    ],
    "straight": [
        ("3131", "The social cost of lying", "The statement says dishonesty is punished by dying without being loved.", "Does it suggest that people who lie have few friends?"),
        ("4028", "An operation for an eyelash", "A publicist had an operation for an ingrown eyelash.", "Does the statement imply she needed surgery?"),
        ("3012", "Who gives the bride away", "In some weddings, the bride's family gives her away.", "Is it always the father who does it?"),
    ],
    "expected": [
        ("5005", "A splash in the lake", "Bill jumps into a lake, making a large splash.", "Did Bill go for a swim?"),
        ("5017", "An end-of-month bill", "A bill is payable by the end of the month.", "Did he need to pay by the 31st?"),
        ("6004", "A fence for the yard", "A man puts up a fence to stop dogs entering his yard.", "Was he worried his own pet might get out?"),
    ],
}

def interval(rows):
    rng = random.Random(261206)
    groups = [[r for r in rows if r["condition"] == g] for g in GROUPS]
    draws = []
    for _ in range(1500):
        sample = [r for group in groups for r in rng.choices(group,k=len(group))]
        draws.append(100 * sum(r["human_trials"] * r.get("correct",False) - r["human_correct"] for r in sample) / sum(r["human_trials"] for r in sample))
    draws.sort()
    return draws[37], draws[1462]

def validate_manifest(model, content, reference):
    latest = {}
    for number, line in enumerate(content.splitlines(), 1):
        try:
            row = json.loads(line)
            latest[row["item_id"]] = row
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{model}: malformed record at line {number}") from error
    rows = list(latest.values())
    baseline = {}
    for item, row in latest.items():
        condition, gold = row.get("condition"), row.get("gold")
        trials, correct = row.get("human_trials"), row.get("human_correct")
        if (condition not in GROUPS or gold not in ("yes", "no")
                or type(trials) is not int or type(correct) is not int or not 0 <= correct <= trials or trials == 0):
            raise ValueError(f"{model}, item {item}: invalid baseline fields")
        baseline[item] = condition, gold, trials, correct
        if reference is not None and reference.get(item) != baseline[item]:
            raise ValueError(f"{model}, item {item}: baseline does not match other manifests")
        if row.get("status") not in ("scored", "invalid_answer"):
            raise ValueError(f"{model}, item {item}: unresolved result")
        if row.get("model") != model:
            raise ValueError(f"{model}, item {item}: recorded model {row.get('model')!r} does not match manifest")
        if row["status"] == "scored":
            answer = row.get("answer")
            if answer not in ("yes", "no") or row.get("correct") is not (answer == gold):
                raise ValueError(f"{model}, item {item}: incorrect scoring fields")
        elif row.get("correct", False) is not False:
            raise ValueError(f"{model}, item {item}: invalid answer must count as incorrect")
    if Counter(r["condition"] for r in rows) != {"joke": 160, "straight": 160, "expected": 80}:
        raise ValueError(f"{model}: expected 160 joke, 160 straight and 80 expected items")
    if sum(r["human_trials"] for r in rows) != 9480:
        raise ValueError(f"{model}: expected 9480 human trials")
    return rows, baseline


def weighted_accuracy(rows):
    trials = sum(r["human_trials"] for r in rows)
    model_correct = sum(r.get("correct", False) * r["human_trials"] for r in rows)
    return 100 * model_correct / trials, 100 * sum(r["human_correct"] for r in rows) / trials


def divergence_examples(manifests, baseline):
    by_model = {model: {row["item_id"]: row for row in rows}
                for model, (_, rows) in manifests.items()}

    def model_successes(item):
        return sum(rows[item].get("correct", False) for rows in by_model.values())

    shared_misses = sum(model_successes(item) == 0 for item in baseline)
    parts = [
        '<section aria-labelledby="diverged"><h2 id="diverged">Where models and people diverged</h2>',
        f'<p>Across the full benchmark, all three models missed <strong>{shared_misses} of {len(baseline)} items</strong>.</p>',
        '<p>Selected examples put shared misses first. The prompts below are paraphrased. '
        'Scores use the original items and the benchmark answer key, which includes implied meanings '
        'that readers may interpret differently.</p>',
    ]
    for group, title in GROUP_TITLES.items():
        total = sum(condition == group for condition, *_ in baseline.values())
        missed = sum(condition == group and model_successes(item) == 0
                     for item, (condition, *_) in baseline.items())
        parts.append(f'<h3>{title}</h3><p>All three models missed {missed} of {total} items.</p>')
        for item, label, statement, probe in EXAMPLES[group]:
            condition, gold, trials, correct = baseline[item]
            if condition != group:
                raise ValueError(f"Example {item} is listed under the wrong condition")
            successes = model_successes(item)
            outcome = {0: "All three models missed", 3: "All three models got it right"}.get(
                successes, f"{successes} of 3 models got it right")
            answers = " · ".join(
                f"{MODELS[model]}: {html.escape(rows[item].get('answer', 'unscorable').capitalize())}"
                for model, rows in by_model.items()
            )
            parts.append(
                f'<article class="example"><h4>{html.escape(label)}</h4><p class="outcome">{outcome}</p>'
                f'<p>{html.escape(statement)} <strong>{html.escape(probe)}</strong></p>'
                f'<p>Benchmark answer: <strong>{gold.capitalize()}</strong> · '
                f'People correct: <strong>{correct}/{trials} ({correct / trials:.0%})</strong></p>'
                f'<p>{answers} · Item {item}</p></article>'
            )
    return "".join(parts) + "</section>"


def build_report(results, output):
    summary = []
    index = None
    manifests = {}
    protocol_path = results / "full-protocol.json"
    protocol_content = protocol_path.read_bytes()
    protocol = parse_protocol(protocol_content, protocol_path)
    for model in MODELS:
        content = (results / (model + ".jsonl")).read_bytes()
        rows, index = validate_manifest(model, content, index)
        manifests[model] = content, rows
    for model, name in MODELS.items():
        _, rows = manifests[model]
        for group in ["all",*GROUPS]:
            subset = [r for r in rows if group=="all" or r["condition"]==group]
            trials = sum(r["human_trials"] for r in subset)
            score, human = weighted_accuracy(subset)
            lo,hi = interval(subset)
            summary.append(dict(model=name,condition=group,items=len(subset),trials=trials,
                                model_pct=score,human_pct=human,gap=score-human,ci_low=lo,ci_high=hi))
    examples = divergence_examples(manifests, index)
    output.mkdir(parents=True, exist_ok=True)
    for model, (content, _) in manifests.items():
        (output / (model + ".jsonl")).write_bytes(content)
    with (output/"scores.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]); writer.writeheader(); writer.writerows(summary)
    (output/"protocol.json").write_bytes(protocol_content)
    sections=[]
    for group,title in zip(["all",*GROUPS],["All items","Jokes","Straight counterparts","Expected endings"]):
        subset=[r for r in summary if r["condition"]==group]
        table="".join(f'<tr><th>{r["model"]}</th><td>{r["model_pct"]:.2f}%</td><td>{r["gap"]:+.2f}</td><td>{r["ci_low"]:+.2f} to {r["ci_high"]:+.2f}</td></tr>' for r in subset)
        sections.append(f'<section><h2>{title}</h2><p>{subset[0]["items"]} items · Human accuracy {subset[0]["human_pct"]:.2f}%</p><table><thead><tr><th>Model</th><th>Accuracy</th><th>Gap (pp)</th><th>95% interval (pp)</th></tr></thead><tbody>{table}</tbody></table></section>')
    links=" · ".join(f'<a href="{m}.jsonl">{n}</a>' for m,n in MODELS.items())
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HumanBench | Turing Jest</title><style>
    *{box-sizing:border-box}body{margin:0;background:#faf8f3;color:#22261e;font:16px/1.5 system-ui}main{max-width:900px;margin:auto;padding:32px clamp(16px,5vw,64px) 70px}header{font-weight:750;border-bottom:2px solid;padding-bottom:14px;color:#234c38}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.05}h1{font-size:clamp(42px,7vw,78px);letter-spacing:-.045em;margin-bottom:12px}h2{font-size:32px;margin-bottom:6px}section{margin:40px 0}p{max-width:75ch}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px 4px;border-bottom:1px solid #c8cebf;text-align:right}th:first-child{text-align:left}thead{background:#e5ecdf}a{color:#215a3c}.example{margin:12px 0;padding:14px 18px;border-left:3px solid #8ba290;background:#f0f2e9}.example h4,.example p{margin:0 0 6px}.example p:last-child{margin-bottom:0}.outcome{color:#315a44;font-weight:650}@media(max-width:520px){table{font-size:12px}}</style><main><header>HumanBench · <a href="https://github.com/Prabhat2211/humanbench">Source on GitHub</a></header><h1>Understanding a joke</h1><p>Each of the three models was scored on the same <strong>400 unique yes/no items</strong>, for <strong>1,200 model-item evaluations</strong>. The set contains 160 jokes, 160 straight counterparts, and 80 expected endings. The human comparison uses <strong>9,480 responses from 158 participants</strong> in the released data.</p>"""
    page+="".join(sections)+examples
    page+=f'''<section><h2>Method and data</h2><p>Scores weight each item by its number of human trials. Positive gaps indicate higher model accuracy. Intervals use 1,500 paired item bootstrap draws stratified by condition, treating human responses to each item as fixed. They describe item sampling uncertainty. One final response per model and item was evaluated at {html.escape(str(protocol["effort"]))} effort with a {html.escape(str(protocol["output_token_cap"]))}-token output limit. Invalid answers count as incorrect. The human baseline uses 9,480 released trials from 158 participants. The study names 160 participants. Public availability of these questions means prior exposure during model training is possible.</p><p><a href="scores.csv">Score table</a> · <a href="protocol.json">Run protocol</a> · <a href="https://github.com/seantrott/humor_llms">Turing Jest data</a></p><p>Run manifests: {links}</p></section><section><h2>Benchmark catalog</h2><p><a href="https://sarcbench.com/methodology">SarcBench</a> measures sarcasm interpretation. <a href="https://arxiv.org/abs/2507.21476">HumorBench</a> tests cartoon-caption explanations. <a href="https://disi-unibo-nlp.github.io/Phunny/">Phunny</a> evaluates pun reasoning.</p></section></main></html>'''
    (output/"index.html").write_text(page)
    for r in summary:
        if r["condition"]=="all": print(r)
def main(results=Path("results"), output=OUT):
    try:
        build_report(results, output)
    except (OSError, ValueError) as error:
        print(f"Report: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
