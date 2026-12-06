"""Compatibility entry point for humanbench.baseline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from humanbench.baseline import main

if __name__ == "__main__":
    raise SystemExit(main())
