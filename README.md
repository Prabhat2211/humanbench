# HumanBench

[Live results on GitHub Pages](https://prabhat2211.github.io/humanbench/)

HumanBench evaluates language models from OpenAI, Anthropic, and Google against released human judgments. The Turing Jest leaderboard covers joke detection, appreciation, and comprehension.

## Reproduce the leaderboard

The live leaderboard compares Gemini 4 Carbon, GPT-6.2 Astra, Claude Fable 5.2, and people on 160 matched joke and straight-control pairs. It covers detection, appreciation, comprehension, and final-word surprisal.

Build it from the saved answers using Python with Matplotlib and Pandoc. Put the three released CSV files (stimuli, appreciation, and comprehension) and the classification and comprehension notebooks in `DATA_DIR`. The benchmark revision and filenames are recorded in [the run protocol](results/turing-jest-leaderboard/protocol.json).

```sh
python3 -m scripts.build_turing_jest_leaderboard "$DATA_DIR" \
  results/turing-jest-leaderboard results/turing-jest-leaderboard/examples.json runs/leaderboard-build
sh scripts/build_turing_jest_leaderboard_page.sh runs/leaderboard-build site/dist
```

Open `site/dist/index.html`. This build uses no credentials or model calls. The legacy 400-item comprehension report can be built separately with `python3 -m humanbench report --output site/legacy`.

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

Prefix each command with `python3 -m humanbench`. On macOS or Linux, start a fresh full study with `python3 -m humanbench full --results runs/turing-jest`. Resume requires the same protocol and a single writer. It skips scored items and terminal invalid answers, and retries unresolved items. A run exits nonzero when any provider still has unresolved items. Build its report with `python3 -m humanbench report --results runs/turing-jest`. The study runner pins the two upstream data blobs by hash. [Turing Jest data and study code](https://github.com/seantrott/humor_llms)

## Offline tests

Run `python3 -B -m unittest discover -v`. CI runs the same suite without credentials.

## Repository layout

`humanbench/` contains the CLI, provider adapters, shared evaluator, Turing Jest study, and report builder. `results/` holds the original run records. The `main` branch contains the source and the `humanbench-pages` branch serves the generated static site.
