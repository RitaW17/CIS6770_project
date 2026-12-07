"""Small model, exhaustive run, read at several dip depths tau (paper Table 2, Sections 6.1-6.2).

Every position was queried, so the block means are exact and the decision at any tau is
exact too: an input is rejected at tau when its largest block-level dip D(H) is >= tau/2.
No model calls. Run from the repository root:
    python3 scripts/analysis/small_model_tau.py
Writes results/analysis/small_model_tau.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "common"))
from analysis import wilson  # noqa: E402

FILLS = ["0.03", "0.06", "0.12", "0.25"]
TAUS = [0.15, 0.3, 0.4]


def dip(H):
    """Largest min(H(b1), H(b3)) - H(b2) over b1 < b2 < b3, and the b2 that attains it."""
    return max((min(max(H[:b]), max(H[b + 1:])) - H[b], b) for b in range(1, len(H) - 1))


def robust_dip(H, se, z=2.0):
    """The same dip after moving every block z standard errors against it."""
    B = len(H)
    return max(min(H[i] - z * se[i], H[l] - z * se[l]) - (H[j] + z * se[j])
               for i in range(B) for j in range(i + 1, B) for l in range(j + 1, B))


lines = []
out = lines.append
out("Small model (local/qwen3-1.7b), exhaustive run: rejected at tau if the exact block dip D(H) >= tau/2")
out(f"{'fill':>5} {'tokens':>7} {'n':>4} {'N':>3} {'mean h':>7}  " + "  ".join(f"tau={t:<4}" for t in TAUS)
    + "  median dip  range")
for f in FILLS:
    d = json.loads((ROOT / f"results/part2/part2_local_qwen3-1.7b_fill{f}_exact.json").read_text())
    I = d["instances"]
    D = np.array([dip(x["block_means"])[0] for x in I])
    rej = ["%2d/%-2d" % ((D >= t / 2).sum(), len(D)) for t in TAUS]
    out(f"{float(f) * 100:4.0f}% {I[0]['prompt_tokens']:7,d} {d['n_records']:4d} {len(I):3d} "
        f"{np.mean([x['mean_h'] for x in I]):7.2f}  " + "  ".join(f"{r:>8}" for r in rej)
        + f"  {np.median(D):10.2f}  {D.min():.2f}-{D.max():.2f}")
    if f == "0.12":
        k = int((D >= 0.2).sum())
        lo, hi = wilson(k, len(D))
        where = np.bincount([dip(x["block_means"])[1] for x in I], minlength=10)
        M = np.array([x["block_means"] for x in I])
        avg, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M))
        detail = [
            f"  12% fill: rejected at tau=0.4: {k}/{len(D)}, 95% Wilson [{lo:.2f}, {hi:.2f}]",
            f"  12% fill: block of the deepest dip (0 = 0-10% depth): {where.tolist()}"
            f"  -> {where[2:5].sum()}/{len(D)} at 20-50% depth",
            "  12% fill: average block curve " + " ".join(f"{v:.2f}" for v in avg),
            f"  12% fill: average curve dip {dip(avg)[0]:.2f}; after moving each block 2 SE against it "
            f"{robust_dip(avg, se):.2f} (threshold tau/2 = 0.075 at tau = 0.15)",
        ]
lines += detail
text = "\n".join(lines)
print(text)
(ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
(ROOT / "results/analysis/small_model_tau.txt").write_text(text + "\n")
