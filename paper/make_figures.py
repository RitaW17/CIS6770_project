"""Figures of the paper, from the result files. Run from the repository root:
    python3 paper/make_figures.py          (needs numpy and matplotlib)
Writes paper/figures/*.pdf. No model calls.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "pdf.fonttype": 42,
})
INK, RED, TEAL, GRAY, LIGHT, GOLD = "#22223B", "#C8423F", "#2A9D8F", "#8D93A5", "#E3E5EB", "#D99A2B"
CENTERS = (np.arange(10) + 0.5) * 10
BINS = [0, 0.05, 0.4, 0.8, 0.95, 1.0001]
BIN_LABELS = ["<0.05", "0.05-0.4", "0.4-0.8", "0.8-0.95", ">0.95"]


def load(path):
    return json.loads((RES / path).read_text())


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def blocks(n, B=10):
    return [(b * n // B + 1, (b + 1) * n // B) for b in range(B)]


def deepest(H):
    return max(range(1, len(H) - 1), key=lambda b: min(max(H[:b]), max(H[b + 1:])) - H[b])


# ---------- Figure 1: (a) averaging trap, (b) broad V and Tester 1's samples (synthetic) ----------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.92))
x = np.linspace(0, 1, 200)
A, Bc = 0.92 - 0.6 * x ** 0.6, 0.92 - 0.6 * (1 - x) ** 0.6
ax = axes[0]
ax.plot(x, A, color=TEAL, lw=1.6, ls="--", label="input A (primacy only)")
ax.plot(x, Bc, color=GRAY, lw=1.6, ls="--", label="input B (recency only)")
ax.plot(x, (A + Bc) / 2, color=RED, lw=2.2, label="average of A and B")
ax.set_xticks([0, 0.5, 1], ["start", "middle", "end"]); ax.set_ylim(0.0, 1.0)
ax.set_xlabel("position of the gold record"); ax.set_ylabel("$h$")
ax.legend(frameon=False, loc="lower center", ncol=1, fontsize=7, handlelength=1.8)
ax.set_title("(a) The averaging trap", loc="left")
ax = axes[1]
n = 100
xs = np.arange(n)
h = np.where((xs >= 40) & (xs < 62), 0.35, 0.88)
ax.step(xs, h, where="mid", color=INK, lw=1.6)
for lo, hi, lab, col in [(12, 32, "$I_1$", TEAL), (40, 62, "$I_2$", RED), (70, 90, "$I_3$", TEAL)]:
    ax.axvspan(lo, hi, color=col, alpha=0.14, lw=0)
    ax.text((lo + hi) / 2, 1.0, lab, ha="center", color=col, fontsize=10)
    ax.annotate("", xy=(lo, 0.06), xytext=(hi, 0.06), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.8))
    ax.text((lo + hi) / 2, 0.1, r"$\geq\varepsilon n$", ha="center", fontsize=8, color="#444444")
s = np.sort(np.random.default_rng(7).choice(n, 21, replace=False))
ax.scatter(s, h[s], s=10, color=GRAY, zorder=3)
pick = [s[(s >= 12) & (s < 32)][0], s[(s >= 40) & (s < 62)][1], s[(s >= 70) & (s < 90)][-1]]
ax.plot(pick, h[pick], color=RED, lw=1.2, zorder=4)
ax.scatter(pick, h[pick], s=26, color=RED, zorder=5)
ax.annotate("", xy=(66, 0.35), xytext=(66, 0.88), arrowprops=dict(arrowstyle="<->", color=RED, lw=1))
ax.text(67, 0.6, r"$\geq\tau$", color=RED, fontsize=10)
ax.set_ylim(0, 1.1); ax.set_xlim(0, 100); ax.set_xticks([]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("position $i$"); ax.set_ylabel("$h(i)$")
ax.set_title(r"(b) An $(\varepsilon,\tau)$-broad V and Tester 1's samples", loc="left")
fig.tight_layout(w_pad=2)
save(fig, "fig1_trap_broadv.pdf")

# ---------- Figure 2: raw h vs block means, two 27B inputs at 99% fill ----------
def instance(path, seed):
    d = load(path)
    I = next(i for i in d["instances"] if i["seed"] == seed)
    p, hh = np.array(I["positions"]), np.array(I["h"])
    o = np.argsort(p)
    return p[o] / d["n_records"], hh[o], np.array(I["block_means"])


fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.92), sharey=True)
for ax, (pp, hh, bb), title, col in [
        (axes[0], instance("part2/part2_parcc_Qwen_fill0.99.json", 9010), "(a) Flat input with isolated misses", TEAL),
        (axes[1], instance("part2/part2_parcc_Qwen_fill0.99_seeds5100.json", 5100), "(b) Input with a systematic middle dip", RED)]:
    for k in range(11):
        ax.axvline(k / 10, color=LIGHT, lw=0.6, zorder=0)
    low = hh < 0.5
    ax.scatter(pp[~low], hh[~low], s=3, color=GRAY, alpha=0.6, lw=0)
    ax.scatter(pp[low], hh[low], s=8, color=INK, lw=0)
    ax.plot((np.arange(10) + 0.5) / 10, bb, color=col, lw=1.8, marker="o", ms=3.5, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("depth of the gold record (10 blocks)")
    ax.set_title(title, loc="left")
axes[0].set_ylabel(r"$h(i)$ (dots), $H(b)$ (line)")
fig.tight_layout(w_pad=1.5)
save(fig, "fig2_jagged_blocks.pdf")

# ---------- Figure 3: small model, single inputs and their average (exact) ----------
e = load("part2/part2_local_qwen3-1.7b_fill0.12_exact.json")
byg = {I["gold"][1]: np.array(I["block_means"]) for I in e["instances"]}
M = np.array([I["block_means"] for I in e["instances"]])
fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.92), sharey=True)
ax = axes[0]
for g, col in [("edition", RED), ("zipper", INK), ("brings", GOLD), ("epic", TEAL), ("dunk", GRAY)]:
    ax.plot(CENTERS, byg[g], marker="o", ms=2.5, lw=1.2, color=col, label=g)
ax.set_title("(a) Five single inputs (exact block means)", loc="left")
ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.12, 0.72), ncol=2)
ax.set_ylabel("block mean $H(b)$"); ax.set_xlabel("depth (%)"); ax.set_ylim(-0.03, 1.05)
ax = axes[1]
for row in M:
    ax.plot(CENTERS, row, color=GRAY, lw=0.5, alpha=0.35)
avg, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M))
ax.fill_between(CENTERS, avg - 2 * se, avg + 2 * se, color=RED, alpha=0.15, lw=0)
ax.plot(CENTERS, avg, color=RED, lw=2, marker="o", ms=3)
ax.set_title("(b) All 40 inputs (gray) and their average", loc="left")
ax.set_xlabel("depth (%)")
fig.tight_layout(w_pad=1.5)
save(fig, "fig3_small_model.pdf")

# ---------- Figure 4: (a) strict test of 'zipper', (b) small model vs context length ----------
st = load("part2/part2_parcc_Qwen_fill0.99_seeds9012_strict_tau0.4.json")["instances"][0]
HB, SE = np.array(st["block_means"]), np.array(st["block_se"])
b2 = deepest(HB)
left, right = int(np.argmax(HB[:b2])), b2 + 1 + int(np.argmax(HB[b2 + 1:]))
lo_side = min(HB[left], HB[right])
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.02))
ax = axes[0]
cols = [INK if i in (left, right) else RED if i == b2 else LIGHT for i in range(10)]
ax.bar(CENTERS, HB, width=7.5, color=cols, yerr=SE, error_kw=dict(lw=0.7, capsize=1.5, ecolor="#555555"))
for i, v in enumerate(HB):
    ax.text(CENTERS[i], v + SE[i] + 0.025, f"{v:.2f}", ha="center", fontsize=6)
ax.annotate("", xy=(CENTERS[b2] + 5, HB[b2]), xytext=(CENTERS[b2] + 5, lo_side),
            arrowprops=dict(arrowstyle="<->", color=RED, lw=1))
ax.text(44, 0.95, rf"$\hat D={lo_side:.3f}-{HB[b2]:.3f}={lo_side - HB[b2]:.2f}$", color=RED, fontsize=8)
ax.axhline(lo_side, color=INK, lw=0.6, ls=":")
ax.set_ylim(0, 1.08); ax.set_xlabel("depth (%)"); ax.set_ylabel(r"$\hat H(b)$")
ax.set_title(r"(a) Big model, strict test ($R=300$)", loc="left")
ax = axes[1]
for f, col in zip(["0.03", "0.06", "0.12", "0.25"], [TEAL, GOLD, RED, INK]):
    Mf = np.array([I["block_means"] for I in load(f"part2/part2_local_qwen3-1.7b_fill{f}_exact.json")["instances"]])
    ax.plot(CENTERS, Mf.mean(0), marker="o", ms=2.5, lw=1.3, color=col, label=f"{float(f) * 100:.0f}%")
ax.set_ylim(-0.13, 1.05); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("depth (%)"); ax.set_ylabel("average block mean")
ax.legend(frameon=False, fontsize=7, loc="lower center", ncol=5, columnspacing=1.2, handlelength=1.5, borderaxespad=0.1)
ax.text(2, -0.085, "fill:", fontsize=7)
ax.set_title("(b) Small model, average curve vs. context length", loc="left")
fig.tight_layout(w_pad=1.5)
save(fig, "fig4_strict_and_length.pdf")

# ---------- Figure 5: inside the dip, distribution of single-position h ----------
sp, sh = np.array(st["positions"]), np.array(st["h"])
nB = 21612
Bb = blocks(nB)
big = [(name, np.histogram(sh[(sp >= Bb[b][0]) & (sp <= Bb[b][1])], bins=BINS)[0])
       for name, b in [("0-10% (start)", 0), (f"{b2 * 10}-{b2 * 10 + 10}% (dip)", b2), ("90-100% (end)", 9)]]
first, dipb, last = [], [], []
Bs = blocks(e["n_records"])
for I in e["instances"]:
    p, hh = np.array(I["positions"]), np.array(I["h"])
    sel = lambda b: hh[(p >= Bs[b][0]) & (p <= Bs[b][1])]
    first += list(sel(0)); dipb += list(sel(deepest(I["block_means"]))); last += list(sel(9))
small = [(name, np.histogram(v, bins=BINS)[0]) for name, v in
         [("first block", first), ("each input's dip block", dipb), ("last block", last)]]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.92), sharey=True)
for ax, data, title in [(axes[0], big, "(a) Big model, 'zipper' (300 samples per block)"),
                        (axes[1], small, "(b) Small model, 40 inputs, every position")]:
    w = 0.26
    for k, ((name, cnt), col) in enumerate(zip(data, [INK, RED, LIGHT])):
        ax.bar(np.arange(5) + (k - 1) * w, cnt / cnt.sum(), width=w, color=col, label=name,
               edgecolor="#999999" if col == LIGHT else col, lw=0.4)
    ax.set_xticks(np.arange(5), BIN_LABELS); ax.set_xlabel("$h(i)$ at a single position")
    ax.set_title(title, loc="left"); ax.legend(frameon=False, fontsize=7, loc="upper center")
    ax.set_ylim(0, 0.95)
axes[0].set_ylabel("fraction of positions")
fig.tight_layout(w_pad=1.5)
save(fig, "fig5_inside_dip.pdf")

# ---------- Figure A1: why blocks have at most eps*n/2 positions (synthetic) ----------
fig, axes = plt.subplots(2, 1, figsize=(5.2, 1.9), sharex=True)
I2 = (45, 65)
for ax, size, title in [(axes[0], 10, r"blocks of size $\varepsilon n/2$: $I_2$ fully contains a block"),
                        (axes[1], 20, r"blocks of size $\varepsilon n$: every block straddles the edge of $I_2$")]:
    ax.add_patch(Rectangle((I2[0], 0.55), I2[1] - I2[0], 0.35, color=RED, alpha=0.25, lw=0))
    ax.text(I2[0] - 1, 0.72, r"$I_2$", ha="right", va="center", color=RED)
    for s0 in range(0, 100, size):
        inside = s0 >= I2[0] and s0 + size <= I2[1]
        ax.add_patch(Rectangle((s0 + 0.4, 0.05), size - 0.8, 0.35, color=RED if inside else LIGHT, lw=0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5)
axes[1].set_xlabel(r"positions ($n=100$, $\varepsilon=0.2$)")
fig.tight_layout()
save(fig, "figA1_blocks.pdf")
print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.pdf"))))
