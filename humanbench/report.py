"""Verify completed run files and render a buildless report."""
import csv
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

MODELS = {"gpt-6.2-astra":"GPT-6.2 Astra","claude-fable-5-2":"Claude Fable 5.2","gemini-4-carbon":"Gemini 4 Carbon"}
GROUPS = ["joke","straight","expected"]
OUT = Path("site/dist")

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


def build_report(results, output):
    summary = []
    details = []
    index = None
    manifests = {}
    protocol_content = (results / "full-protocol.json").read_bytes()
    protocol = json.loads(protocol_content)
    if not isinstance(protocol, dict) or not {"prompt", "effort", "output_token_cap", "dataset_blobs"} <= protocol.keys():
        raise ValueError("Invalid run protocol")
    for model in MODELS:
        content = (results / (model + ".jsonl")).read_bytes()
        rows, index = validate_manifest(model, content, index)
        manifests[model] = content, rows
    for model, name in MODELS.items():
        _, rows = manifests[model]
        reasons = Counter(r.get("reason") or "reason unavailable"
                          for r in rows if r["status"] == "invalid_answer")
        invalid = sum(reasons.values())
        breakdown = ", ".join(f"{label.replace('_', ' ')}: {count}" for label, count in sorted(reasons.items()))
        suffix = f" ({html.escape(breakdown)})" if breakdown else ""
        details.append(f"<p>{name} returned {len(rows)-invalid} scorable answers and {invalid} incomplete or invalid answers{suffix}.</p>")
        reverse = [r["item_id"] for r in rows if r.get("correct") and 2*r["human_correct"] < r["human_trials"]]
        details.append(f'<details><summary>{name} · {len(reverse)} items correct where most people missed</summary><p>{html.escape(", ".join(reverse)) or "None"}</p></details>')
        misses = [r["item_id"] for r in rows if not r.get("correct") and r["human_correct"] > r["human_trials"]/2]
        details.append(f'<details><summary>{name} · {len(misses)} items missed where most people answered correctly</summary><p>{html.escape(", ".join(misses)) or "None"}</p></details>')
        for group in ["all",*GROUPS]:
            subset = [r for r in rows if group=="all" or r["condition"]==group]
            trials = sum(r["human_trials"] for r in subset)
            score, human = weighted_accuracy(subset)
            lo,hi = interval(subset)
            summary.append(dict(model=name,condition=group,items=len(subset),trials=trials,
                                model_pct=score,human_pct=human,gap=score-human,ci_low=lo,ci_high=hi))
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
    *{box-sizing:border-box}body{margin:0;background:#faf8f3;color:#22261e;font:16px/1.5 system-ui}main{max-width:900px;margin:auto;padding:32px clamp(16px,5vw,64px) 70px}header{font-weight:750;border-bottom:2px solid;padding-bottom:14px;color:#234c38}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.05}h1{font-size:clamp(42px,7vw,78px);letter-spacing:-.045em;margin-bottom:12px}h2{font-size:32px;margin-bottom:6px}section{margin:40px 0}p{max-width:75ch}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px 4px;border-bottom:1px solid #c8cebf;text-align:right}th:first-child{text-align:left}thead{background:#e5ecdf}a{color:#215a3c}summary{cursor:pointer}details{padding:8px 0}details p{overflow-wrap:anywhere}@media(max-width:520px){table{font-size:12px}}</style><main><header>HumanBench · <a href="https://github.com/Prabhat2211/humanbench">Source on GitHub</a></header><h1>Understanding a joke</h1><p>Three models answered the same 400 yes/no comprehension questions as the people in Turing Jest.</p>"""
    page+="".join(sections)+"<section><h2>Where models and people diverged</h2>"+"".join(details)+"</section>"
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
