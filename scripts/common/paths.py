"""Repository paths, and the results writer shared by every part."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repository root
RESULTS = ROOT / "results"                       # results/partN/...
CACHE = ROOT / "cache"                           # model answers (git-ignored)
ENV = ROOT / ".env"                              # API key (git-ignored)


def part_dir(part):
    d = RESULTS / part
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_results(part, value, name="results.json"):
    """Write every number of one part to results/<part>/results.json."""
    path = part_dir(part) / name
    with open(path, "w") as f:
        json.dump(value, f, indent=2)
    return path
