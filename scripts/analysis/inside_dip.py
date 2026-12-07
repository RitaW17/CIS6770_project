"""How the two models fail inside the dip (paper Section 6.4, Figure 5).

27B model: the strict run on 'zipper' (results/part2/..._seeds9012_strict_tau0.4.json).
The distribution of h in the first block, the dip block (60-70%) and the last block, how
often the gold value is still the top token in the dip, and which records win when it is
not. The losing token comes from the answer cache (cache/parcc_Qwen.jsonl); the instance
is rebuilt from its seed to find the record that holds that value. No model calls.

Small model: the exhaustive run at 12% fill (h at every position of 40 inputs; the dip
block is each input's deepest block) and the wrong answers recorded by Part 1 at the
same fill (results/part1/part1_local_qwen3-1.7b_random.json).

Run from the repository root (needs cache/parcc_Qwen.jsonl and cache/value_tokens_qwen3.json):
    python3 scripts/analysis/inside_dip.py
Writes results/analysis/inside_dip.txt.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "common"))
from oracle import PREFILL, norm  # noqa: E402
from task import make_dense_instance, build_dense_prompt  # noqa: E402
from value_tokens import value_tokens  # noqa: E402

BINS = [0, 0.05, 0.4, 0.8, 0.95, 1.0001]
LABELS = ["<0.05", "0.05-0.4", "0.4-0.8", "0.8-0.95", ">0.95"]
lines = []
out = lines.append


def blocks(n, B=10):
    return [(b * n // B + 1, (b + 1) * n // B) for b in range(B)]


def hist(name, h):
    c = np.histogram(h, bins=BINS)[0]
    out(f"  {name:<24} {len(h):5d} positions  " + "  ".join(f"{l} {v:4d}" for l, v in zip(LABELS, c))
        + f"   median {np.median(h):.2f}")


# ---------------- 27B model ----------------
d = json.loads((ROOT / "results/part2/part2_parcc_Qwen_fill0.99_seeds9012_strict_tau0.4.json").read_text())
I = d["instances"][0]
n, model = d["n_records"], d["model"]
pos, h = np.array(I["positions"]), np.array(I["h"])
inst = make_dense_instance(n, value_tokens(model), I["seed"], keys=d["keys"])
gold_key, gold_val = inst["gold"]
cache = {}
for line in open(ROOT / "cache" / (model.replace("/", "_") + ".jsonl")):
    try:
        r = json.loads(line)
        cache[r["id"]] = r
    except json.JSONDecodeError:
        pass


def record(p):
    qid = hashlib.sha256(f"{model}\n{PREFILL}\n{build_dense_prompt(inst, p)}".encode()).hexdigest()[:24]
    return cache[qid]


out(f"27B model ({model}), strict run, gold key {gold_key} -> '{gold_val}', n = {n}")
B = blocks(n)
for name, b in [("0-10% (start)", 0), ("60-70% (dip)", 6), ("90-100% (end)", 9)]:
    m = (pos >= B[b][0]) & (pos <= B[b][1])
    hist(name, h[m])
dip_pos = pos[(pos >= B[6][0]) & (pos <= B[6][1])]
top = np.mean([norm(record(int(p))["top1"]) == gold_val for p in dip_pos])
out(f"  gold value is the top token at {top:.0%} of the {len(dip_pos)} samples in the dip block")

where = {}
for i, (k, v) in enumerate(inst["distractors"]):
    where.setdefault(v.lower(), (i, k))
wrong = []
for p in sorted(set(pos.tolist())):
    r = record(p)
    t = norm(r["top1"])
    if t == gold_val:
        continue
    src = where.get(t)
    slot = None if src is None else (src[0] + 1 if src[0] + 1 < p else src[0] + 2)
    wrong.append((p, t, slot, None if src is None else src[1]))
named = [w for w in wrong if w[2] is not None]
out(f"  another token wins at {len(wrong)} of {len(set(pos.tolist()))} distinct positions; "
    f"{len(named)} of these name a record in the prompt")
for t, c in collections.Counter(w[1] for w in wrong).most_common(5):
    rec = next((w for w in wrong if w[1] == t), None)
    extra = "" if rec[2] is None else f" (key {rec[3]}, at {rec[2] / n:.0%} depth)"
    out(f"    {t!r:<14} {c:4d} = {c / len(wrong):.0%}{extra}")
top_t = collections.Counter(w[1] for w in wrong).most_common(1)[0][0]
by_block = collections.Counter((w[0] - 1) * 10 // n for w in wrong if w[1] == top_t)
out(f"  '{top_t}' wins most often when the gold record is in blocks {by_block.most_common(2)}")
before = np.mean([w[2] < w[0] for w in named])
out(f"  competing record precedes the gold record: {before:.0%}")

# ---------------- small model ----------------
e = json.loads((ROOT / "results/part2/part2_local_qwen3-1.7b_fill0.12_exact.json").read_text())
ns = e["n_records"]
Bs = blocks(ns)
first, dipb, last = [], [], []
for x in e["instances"]:
    H, p, hh = x["block_means"], np.array(x["positions"]), np.array(x["h"])
    b2 = max(range(1, 9), key=lambda b: min(max(H[:b]), max(H[b + 1:])) - H[b])
    sel = lambda b: hh[(p >= Bs[b][0]) & (p <= Bs[b][1])]
    first += list(sel(0)); dipb += list(sel(b2)); last += list(sel(9))
out("")
out(f"Small model (local/qwen3-1.7b), exhaustive run at 12% fill, {len(e['instances'])} inputs, n = {ns}")
hist("first block", np.array(first))
hist("each input's dip block", np.array(dipb))
hist("last block", np.array(last))
dp = np.array(dipb)
out(f"  dip block: {np.mean(dp < 0.05):.0%} of positions below 0.05, {np.mean(dp > 0.95):.0%} above 0.95")

p1 = json.loads((ROOT / "results/part1/part1_local_qwen3-1.7b_random.json").read_text())
W = [w for x in p1["fills"]["0.12"]["instances"] for w in x["wrong"]]
nm = [w for w in W if w.get("from_pos") is not None]
off = np.array([w["from_pos"] - w["pos"] for w in nm])
pre = np.array([w["shared_prefix_with_gold_key"] for w in nm])
pw = np.array([w["p"] for w in W])
out(f"  Part 1 at 12% fill: {len(W)} wrong answers, {len(nm)} name another record")
out(f"    probability of the wrong answer: median {np.median(pw):.2f}, above 0.9 in {np.mean(pw > 0.9):.0%}")
out(f"    distance to the gold record: median {np.median(np.abs(off)):.0f} records; before the gold record "
    f"{np.mean(off < 0):.0%}; key shares a 3-digit prefix with the gold key {np.mean(pre >= 3):.0%}")

text = "\n".join(lines)
print(text)
(ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
(ROOT / "results/analysis/inside_dip.txt").write_text(text + "\n")
