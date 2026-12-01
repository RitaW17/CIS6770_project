"""Run any experiment script with the local Hugging Face oracle instead of PARCC.

  python3 scripts/colab/run_hf.py scripts/part1/part1.py --model local/qwen3-1.7b --window 32768 ...

Replaces oracle.LiteLLMOracle by hf_oracle.HFOracle before the script imports it; the
script itself is unchanged (same cache, same results files).
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "common"))

import hf_oracle  # noqa: E402
import oracle     # noqa: E402

oracle.LiteLLMOracle = hf_oracle.HFOracle
if len(sys.argv) < 2:
    raise SystemExit(__doc__)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
