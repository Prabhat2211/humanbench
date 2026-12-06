# HumanBench

[Live results on GitHub Pages](https://prabhat2211.github.io/humanbench/)

HumanBench runs yes/no language evaluations across OpenAI, Anthropic, and Gemini. The first study compares three models with people on the same 400 Turing Jest comprehension items.

## Reproduce the report

From the repository root with Python 3.10 or newer, run:

```sh
python3 -m humanbench report
```

Open `site/dist/index.html`. This uses the committed result manifests and requires no credentials or API calls. The score table includes trial-weighted accuracy and paired item-bootstrap intervals.

## Run evaluations

Set the corresponding provider key in your environment or a local `.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`. Live calls incur provider charges.

For a custom evaluation, supply one JSON object per line:

```json
{"item_id":"example-1","prompt":"A ferry left at noon. Did it depart? Answer yes or no.","gold":"yes"}
```

```sh
python3 -m humanbench run cases.jsonl --provider openai --model gpt-6.2-sol --output runs/demo.jsonl
```

The harness sends only the prompt and records the returned answer, correctness, model version, usage, status, and dataset hash. Use a fresh output filename for each custom run. Provider adapters use low effort and cap output at 256 tokens.

| Command | Purpose |
|---|---|
| `check openai` | Verify one provider with an original prompt |
| `baseline STIMULI.csv HUMAN.csv` | Verify the human trial join and accuracy offline |
| `pilot runs/pilot.json` | Run the fixed 30-item GPT Sol pilot |
| `full` | Run or resume the three-model Turing Jest study in results/ |
| `report` | Validate the completed manifests and build the site |

Prefix each command with `python3 -m humanbench`. To run the full study from scratch, use a separate checkout with an empty results directory. Normal resume skips previously scored and invalid model answers and retries transport errors. The study runner pins the two upstream data blobs by hash. [Turing Jest data and study code](https://github.com/seantrott/humor_llms)

## Repository layout

`humanbench/` contains the CLI, provider adapters, shared evaluator, Turing Jest study, and report builder. `results/` holds the original run records. The `main` branch contains the source and the `humanbench-pages` branch serves the generated static site.
