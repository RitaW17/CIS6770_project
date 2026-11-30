"""Part 1 figures. Run from the repo root:  python3 figures/part1_figures.py
Reads results.json and the query caches in cache/; writes PNGs to figures/part1/."""
import os
OUT = "figures/part1/"
os.makedirs(OUT, exist_ok=True)
import json, collections, sys
sys.path.insert(0, '.')
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tester import tester, has_broad_v

QWEN, GEMMA = "#257de0", "#f47230"
INK, INK2, GRID_C = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": "#bbbbbb", "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID_C, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})


def null_model(runs=400, seed=0):
    """0/1 curves with failures at uniformly random slots (no position effect):
    how often each check flags them."""
    rng = np.random.default_rng(seed)
    f = np.round(np.arange(0.0, 0.81, 0.02), 2)
    single, binned, binned2 = [], [], []
    for p in f:
        a = b = c = 0
        for _ in range(runs):
            h = np.ones(100); h[rng.random(100) < p] = 0.0
            a += tester(lambda i, h=h: h[i - 1], 100, 21, 0.1, rng)["decision"] == "reject"
            bins = h.reshape(10, 10).mean(1)
            b += has_broad_v(bins, 0.1, 0.3); c += has_broad_v(bins, 0.2, 0.3)
        single.append(a / runs); binned.append(b / runs); binned2.append(c / runs)
    return {"f": f.tolist(), "single": single, "binned": binned, "binned_eps02": binned2}

GRID = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
R = json.load(open("results.json"))
q = R["part1"]["qwen"]
qcurves = [np.array(c) for c in q["gate3_jitter"]["curves"]]

inst, ntok = collections.defaultdict(dict), {}
for l in open("cache/gemma-ollama_gemma3_4b_h5.jsonl"):
    r = json.loads(l); key, s = r["key"].split("|")
    inst[key][int(s)] = r["result"]["h"]; ntok[key] = r["result"]["n_tokens"]
gcurves = [np.array(c) for c in R["part1"]["gemma"]["gate3_jitter"]["curves"]]

def length_bucket(n):
    return min((2000, 4000, 8000, 16000), key=lambda L: abs(L - n))
g_by_len = collections.defaultdict(list)
for key, d in inst.items():
    if all(s in d for s in GRID):
        g_by_len[length_bucket(ntok[key])].append(float(np.mean([d[s] for s in GRID])))

summary = {}


def block_dip(h, block=10, width=1):
    """Deepest dip on the block-averaged curve: max over I1<I2<I3 (each `width` blocks)
    of min(outer blocks) - max(middle blocks). Equals the largest tau with a broad V."""
    g = np.asarray(h).reshape(-1, block).mean(1); B = len(g); best = -1.0
    wmin = [g[s:s + width].min() for s in range(B - width + 1)]
    wmax = [g[s:s + width].max() for s in range(B - width + 1)]
    for b in range(width, B - 2 * width + 1):
        best = max(best, min(max(wmin[: b - width + 1]), max(wmin[b + width:])) - wmax[b])
    return best


def perm_p(h, width, n=2000, seed=0):
    """Permutation p-value: shuffle h over slots (same number of errors, no position)."""
    r = np.random.default_rng(seed)
    t = block_dip(h, 10, width)
    null = np.array([block_dip(r.permutation(h), 10, width) for _ in range(n)])
    return t, (1 + np.sum(null >= t)) / (n + 1)
rng = np.random.default_rng(7)
def offline_reject(h, runs=1000):
    return float(np.mean([tester(lambda i: h[i - 1], 100, 21, 0.1, rng)["decision"] == "reject" for _ in range(runs)]))

# ---------- Figure 1: h at every slot, raw + 10-slot averages ----------
panels = [(f"Qwen3-1.7B, instance {i + 1}", c, QWEN) for i, c in enumerate(qcurves)] + \
         [(f"gemma3:4b, instance {i + 1}", c, GEMMA) for i, c in enumerate(gcurves)]
fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.15 * len(panels)), sharex=True)
slots = np.arange(1, 101)
for ax, (title, h, col) in zip(axes, panels):
    fails = int((h < 0.5).sum())
    bins = h.reshape(10, 10).mean(1)
    ax.axvspan(0.5, 100.5, color="white")
    ax.scatter(slots, h, s=14, color=col, zorder=3, linewidths=0, label="h at each slot")
    ax.step(np.r_[np.arange(0.5, 100.5, 10), 100.5], np.r_[bins, bins[-1]], where="post",
            color=INK, lw=1.6, zorder=4, label="10-slot average")
    rej = offline_reject(h)
    d1, p1 = perm_p(h, 1)
    d2, p2 = perm_p(h, 2)
    ax.set_title(f"{title}: wrong at {fails}/100 · tester rejects {rej:.0%} · "
                 f"10-slot dip {max(d1, 0):.2f} (" + ("p < 0.001" if p1 < 0.001 else f"p = {p1:.3f}") + ")", color=INK, fontsize=9.5)
    ax.set_ylim(-0.08, 1.08); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("h")
    summary[title] = {"fails": fails, "bins": [round(float(b), 2) for b in bins], "tester_reject": rej,
                      "broad_v_raw_eps02_tau01": bool(has_broad_v(h, 0.2, 0.1)),
                      "broad_v_bins_eps01_tau03": bool(has_broad_v(bins, 0.1, 0.3)),
                      "broad_v_bins_eps02_tau03": bool(has_broad_v(bins, 0.2, 0.3)),
                      "frac_between_005_095": float(np.mean((h > 0.05) & (h < 0.95))),
                      "dip_1block": d1, "p_1block": p1, "dip_2block": d2, "p_2block": p2}
axes[0].legend(loc="lower left", ncol=2, fontsize=9, bbox_to_anchor=(0, 1.15))
axes[-1].set_xlabel("slot of the gold item (1 = start of context, 100 = end)")
axes[-1].set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
fig.subplots_adjust(top=0.905, hspace=0.42)
fig.suptitle("Per-slot curves at 8k tokens are almost all 0 or 1", x=0.06, ha="left", y=0.99,
             fontsize=13, fontweight="bold", color=INK)
fig.text(0.06, 0.968, "h = probability of answering with the gold value. Line = mean of h per 10 slots. "
         "p = permutation test of the deepest 10-slot dip.", ha="left", color=INK2, fontsize=9.5)
fig.savefig(OUT + "fig1_curves_8k.png"); plt.close(fig)

# ---------- Figure 2: distribution of h ----------
qall = [json.loads(l)["result"]["h"] for l in open("cache/qwen3-1.7b-mlx_Qwen3-1.7B-MLX-bf16_h5.jsonl")]
gall = [json.loads(l)["result"]["h"] for l in open("cache/gemma-ollama_gemma3_4b_h5.jsonl")]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
fig.subplots_adjust(wspace=0.3)
edges = np.linspace(0, 1, 21)
for ax, vals, col, name in [(axes[0], qall, QWEN, "Qwen3-1.7B"), (axes[1], gall, GEMMA, "gemma3:4b")]:
    vals = np.array(vals)
    ax.hist(vals, bins=edges, color=col, edgecolor="white", linewidth=2)
    mid = np.mean((vals > 0.05) & (vals < 0.95))
    ax.set_title(f"{name}\n{len(vals)} queries · {mid:.0%} strictly between 0.05 and 0.95", fontsize=9.5)
    ax.set_xlabel("h"); ax.set_ylabel("queries")
    summary[f"hist_{name}"] = {"n": len(vals), "frac_mid": float(mid)}
fig.suptitle("The model is almost always confidently right or confidently wrong", x=0.06, ha="left",
             y=1.1, fontsize=13, fontweight="bold", color=INK)
fig.text(0.06, 1.01, "All Part 1 queries, all lengths.", ha="left", color=INK2, fontsize=9.5)
fig.savefig(OUT + "fig2_h_distribution.png"); plt.close(fig)

# ---------- Figure 3: mean h by length (gate 2) ----------
lens = [2000, 4000, 8000, 16000]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
qby = {int(L): v["mean_h_per_instance"] for L, v in q["gate2_floor_ceiling"].items()}
gby = {int(L): v["mean_h_per_instance"] for L, v in R["part1"]["gemma"]["gate2_floor_ceiling"].items()}
for ax, data, col, name in [(axes[0], qby, QWEN, "Qwen3-1.7B"), (axes[1], gby, GEMMA, "gemma3:4b")]:
    ax.axhspan(0.2, 0.8, color="#f2f2f2", zorder=0)
    xs = np.arange(len(lens))
    for x, L in zip(xs, lens):
        ys = data.get(L, [])
        ax.scatter([x] * len(ys), ys, s=40, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        if ys:
            ax.plot([x - 0.22, x + 0.22], [np.mean(ys)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x + 0.27, np.mean(ys), f"{np.mean(ys):.2f}", va="center", fontsize=9, color=INK)
    ax.set_xticks(xs, ["2k", "4k", "8k", "16k"]); ax.set_xlim(-0.5, len(lens) - 0.3)
    ax.set_ylim(0, 1.05); ax.set_title(name); ax.set_xlabel("context length (tokens)")
    summary[f"gate2_{name}"] = {str(L): [round(x, 3) for x in data.get(L, [])] for L in lens}
axes[0].set_ylabel("mean h over 11 grid slots")
axes[1].text(3.25, 0.5, "gate 2\nband", color=INK2, fontsize=8.5, va="center")
fig.suptitle("Gate 2: harder at longer contexts for gemma; Qwen varies more by instance than by length",
             x=0.06, ha="left", y=1.06, fontsize=12, fontweight="bold", color=INK)
fig.text(0.06, 0.965, "Dots = instances (3 per length), bar = mean. Shaded = 0.2–0.8, where the task is neither too easy nor too hard.",
         ha="left", color=INK2, fontsize=9)
fig.savefig(OUT + "fig3_mean_h_by_length.png"); plt.close(fig)

# ---------- Figure 4: null model ----------
d = null_model()
f = np.array(d["f"])
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(f * 100, d["single"], color=QWEN, lw=2, label="Tester on single slots (m = 21, τ = 0.1)")
ax.plot(f * 100, d["binned"], color="#00b894", lw=2, label="10-slot averages, dip 1 block wide (ε = 0.1, τ = 0.3)")
ax.plot(f * 100, d["binned_eps02"], color="#6a4ce2", lw=2, label="10-slot averages, dip 2 blocks wide (ε = 0.2, τ = 0.3)")
pts = [(t, v) for t, v in summary.items() if not t.startswith(("hist", "gate2"))]
for t, v in pts:
    col = GEMMA if "gemma" in t else QWEN
    ax.scatter(v["fails"], v["tester_reject"], s=70, color=col, edgecolor="white", linewidth=2, zorder=5)
ax.scatter([], [], s=60, color=QWEN, label="Actual Qwen curves (tester, single slots)")
ax.scatter([], [], s=60, color=GEMMA, label="Actual gemma curves (tester, single slots)")
ax.set_xlabel("% of slots where the model answers wrong (placed at random: no position effect)")
ax.set_ylabel("fraction of curves flagged")
ax.set_ylim(-0.03, 1.05); ax.set_xlim(0, 82)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3), fontsize=8.8)
ax.set_title("")
fig.suptitle("With no position effect at all, the single-slot tester still rejects most curves",
             x=0.06, ha="left", y=1.02, fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.06, 0.955, "Simulated 0/1 curves, 400 per point. Only the 2-block-wide check on 10-slot averages stays near 0 (≤ 2.5%).",
         ha="left", color=INK2, fontsize=9.5)
fig.savefig(OUT + "fig4_null_model.png"); plt.close(fig)

json.dump(summary, open(OUT + "summary.json", "w"), indent=1)
print("figures ->", OUT)
