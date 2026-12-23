#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    printf 'Usage: %s STUDY_BUILD_DIR PAGE_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

study=$1
output=$2
repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$output"
pandoc --from=gfm+implicit_figures --to=html5 --standalone \
    --metadata='pagetitle:Turing Jest leaderboard' \
    --metadata='description:Gemini, GPT, Claude, and people compared on Turing Jest humor tasks.' \
    --template="$repo/pages/turing-jest-pilot.html" \
    --output="$output/index.html" "$study/report.md"
cp "$repo/pages/turing-jest-pilot.css" "$output/style.css"
cp "$study/final-word-surprisal.png" "$study/comprehension.png" "$study/turing-jest-scores.csv" "$output/"
