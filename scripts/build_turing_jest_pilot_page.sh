#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

output=$1
repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$output"
pandoc --from=gfm+implicit_figures --to=html5 --standalone \
    --metadata='pagetitle:Turing Jest local pilot' \
    --metadata='description:A local Turing Jest pilot comparing Gemma 3 1B with human responses.' \
    --template="$repo/pages/turing-jest-pilot.html" \
    --output="$output/index.html" "$repo/results/local-turing-jest-pilot.md"
cp "$repo/pages/turing-jest-pilot.css" "$output/style.css"
cp "$repo/results/local-turing-jest-surprisal.png" \
   "$repo/results/local-turing-jest-comprehension.png" "$output/"
