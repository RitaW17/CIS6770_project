"""Part 3: individual inputs or only the average?  (analysis only, no model calls)

Reads the Part 2 instances at one length. For each instance: its block curve, the
binned decision, whether the rejection is robust (witness V keeps margin tau/2 after
moving its blocks 2 SE against it) and its shape (V, flat, primacy, recency, hump).
Then averages the block curves over instances (SE across instances) and runs the same
binned tester on the average. The two answers place the model in the 2x2 table:

                      many instances rejected      few instances rejected
  average has a V     LITM on individual inputs    mixture effect (see shapes)
  average has no V    dips in different places     no effect at this length

Run from the repository root:
  python3 scripts/part3/part3.py --model parcc/Qwen --fill 0.99 | tee results/part3/part3_qwen27b.txt
Writes results/part3/part3_<model>_fill<fill>.json and a _blocks.csv for plotting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
from collections import Counter

from analysis import block_curve_summary, load_json, part2_path, suffix, wilson
from paths import RESULTS, save_results


def report(d, z=2.0, many=0.5, quiet=False):
    """Analysis of one Part 2 file; returns the summary dict (also used by Part 5)."""
    tau, I = d["tau"], d["instances"]
    rows, avg = block_curve_summary(I, tau, z)
    N = len(rows)
    k = sum(r["decision"] == "reject" for r in rows)
    kr = sum(r["robust_reject"] for r in rows)
    rate = k / N if N else float("nan")
    cell = {(True, True): "LITM happens on individual inputs",
            (True, False): "mixture effect: the average dips although few single inputs do",
            (False, True): "single inputs dip, but in different places that cancel in the average",
            (False, False): "no lost-in-the-middle effect at this length"}[(avg["decision"] == "reject", rate >= many)]
    out = {"model": d["model"], "fill": d["fill"], "n_records": d["n_records"], "tau": tau,
           "blocks": d["blocks"], "per_block": d["per_block"], "N": N,
           "rejected": k, "rate": rate, "wilson": wilson(k, N),
           "robust_rejected": kr, "robust_wilson": wilson(kr, N),
           "shapes": dict(Counter(r["shape"] for r in rows)),
           "average": avg, "cell": cell, "many_threshold": many, "instances": rows}
    if quiet:
        return out
    B = d["blocks"]
    print(f"== Part 3: {d['model']}, fill {d['fill']} ({d['n_records']} records), "
          f"B={B} x R={d['per_block']}, tau={tau} ==")
    print(f"{'#':>3} {'seed':>7} {'gold':>12} {'mean h':>6}  block means{'':<{6 * B - 11}} {'shape':>8} {'dec':>7} robust")
    for n, r in enumerate(rows, 1):
        print(f"{n:>3} {r['seed']:>7} {r['gold']:>12} {r['mean_h']:>6.2f}  "
              + " ".join(f"{x:5.2f}" for x in r["block_means"])
              + f" {r['shape']:>8} {r['decision']:>7} {'yes' if r['robust_reject'] else '-'}")
    lo, hi = out["wilson"]
    rlo, rhi = out["robust_wilson"]
    print(f"\nsingle instances: {k}/{N} rejected = {rate:.2f}, 95% Wilson [{lo:.2f}, {hi:.2f}]; "
          f"robust {kr}/{N}, [{rlo:.2f}, {rhi:.2f}]")
    print("shapes: " + ", ".join(f"{s} {c}" for s, c in sorted(out['shapes'].items())))
    print("average curve: " + " ".join(f"{x:5.2f}" for x in avg["block_means"]))
    print("  +/- SE      : " + " ".join(f"{x:5.2f}" for x in avg["block_se"]))
    print(f"  binned tester on the average: {avg['decision']}"
          + (f", witness blocks {avg['witness']}" if avg["witness"] else "")
          + f"; robust margin {avg['robust_margin']:.3f} (needs >= {tau / 2:.3f})")
    print(f"\n2x2 cell (many = rejection rate >= {many}): {cell}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--fill", type=float, default=0.99)
    ap.add_argument("--seeds", type=int, nargs="+", help="read the Part 2 file run with these --seeds")
    ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--tag", default="", help="read the Part 2 file with this tag (e.g. exact)")
    args = ap.parse_args()

    d = load_json(part2_path(args.model, args.fill, args.seeds, args.tag))
    out = report(d, args.z)
    tag = f"part3_{args.model.replace('/', '_')}_fill{args.fill}" + suffix(args.tag)
    path = save_results("part3", out, name=tag + ".json")
    csv = RESULTS / "part3" / f"{tag}_blocks.csv"
    with open(csv, "w") as f:
        f.write("curve,seed," + ",".join(f"b{b}" for b in range(d["blocks"])) + "\n")
        for r in out["instances"]:
            f.write(f"instance,{r['seed']}," + ",".join(f"{x:.4f}" for x in r["block_means"]) + "\n")
        f.write("average,," + ",".join(f"{x:.4f}" for x in out["average"]["block_means"]) + "\n")
        f.write("average_se,," + ",".join(f"{x:.4f}" for x in out["average"]["block_se"]) + "\n")
    print(f"saved to {path} and {csv}")


if __name__ == "__main__":
    main()
