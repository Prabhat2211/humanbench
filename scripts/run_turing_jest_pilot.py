"""Compatibility entry point for humanbench.turing_jest."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from humanbench.turing_jest import main

if __name__ == "__main__":
    raise SystemExit(main())
