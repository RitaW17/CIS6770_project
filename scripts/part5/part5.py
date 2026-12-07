"""Part 5: does the effect depend on length?  (analysis only, no model calls)

Collects every Part 2 file of one model run at different fills (made with
  python3 scripts/part2/part2.py --fill F --instances N
for each F) and puts the Part 3 analysis of each in one table: rejection rate with
Wilson interval, robust rejections, the shapes, and the binned decision on the
averaged curve.

Run from the repository root:
  python3 scripts/part5/part5.py --model parcc/Qwen | tee results/part5/part5_qwen27b.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part3"))

import argparse
import json

import numpy as np

from paths import RESULTS, save_results
from part3 import report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--tag", default="", help="use only the Part 2 files with this tag (e.g. exact)")
    args = ap.parse_args()

    import re
    pat = re.compile(rf"part2_{re.escape(args.model.replace('/', '_'))}_fill[0-9.]+"
                     + (rf"_{re.escape(args.tag)}" if args.tag else "") + r"\.json$")
    files = sorted(f for f in (RESULTS / "part2").glob("part2_*.json") if pat.fullmatch(f.name))
    if not files:
        raise SystemExit("no Part 2 files for this model")
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        if not d["instances"]:
            continue
        s = report(d, quiet=True)
        s["tokens"] = int(np.median([i["prompt_tokens"] for i in d["instances"]]))
        s["mean_h"] = float(np.mean([i["mean_h"] for i in d["instances"]]))
        rows.append(s)
    rows.sort(key=lambda r: r["fill"])

    print(f"== Part 5: {args.model}, rejection rate vs context length ==")
    print(f"{'fill':>5} {'tokens':>8} {'N':>3} {'mean h':>6} {'reject':>7} {'rate':>5} {'95% Wilson':>13} "
          f"{'robust':>6} {'avg curve':>9}  shapes")
    for r in rows:
        lo, hi = r["wilson"]
        print(f"{r['fill']:>5.2f} {r['tokens']:>8} {r['N']:>3} {r['mean_h']:>6.2f} {r['rejected']:>4}/{r['N']:<2} "
              f"{r['rate']:>5.2f}  [{lo:.2f}, {hi:.2f}] {r['robust_rejected']:>6} {r['average']['decision']:>9}  "
              + ", ".join(f"{k} {v}" for k, v in sorted(r["shapes"].items())))
    print("\naveraged block curves:")
    for r in rows:
        print(f"  fill {r['fill']:.2f}: " + " ".join(f"{x:.2f}" for x in r["average"]["block_means"]))
    print("\n2x2 cell per length:")
    for r in rows:
        print(f"  fill {r['fill']:.2f}: {r['cell']}")
    path = save_results("part5", {"model": args.model, "lengths": rows},
                        name=f"part5_{args.model.replace('/', '_')}{'_' + args.tag if args.tag else ''}.json")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
