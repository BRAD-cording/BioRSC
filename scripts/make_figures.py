import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/ubuntu/bior/work/"
FIG = "/home/ubuntu/bior/work/figures/"
import os
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BASE = "#000000"
C_HEAD_R = "#0072B2"   # blue
C_FFN_R = "#E69F00"    # orange
C_HEAD_M = "#56B4E9"   # sky
C_FFN_M = "#D55E00"    # vermillion
C_GF = "#CC79A7"       # purple
C_SC_F = "#009E73"     # green
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def load(name):
    return json.load(open(OUT + name))

# ---------------- FIG 2: scFoundation dual-axis ----------------
scf = load("compress_sweep_result.json")      # {cond: [acc, lo, hi]} seed 123
ct = load("step2_celltype_result.json")       # cell-type seed 123
lg = load("exp1d_logistic_probe.json")        # logistic conditions (no base)
e2 = load("exp2_cpu_result.json")             # base probes
exp1b = load("exp1b_scf_fix_result.json")     # 7-seed weak probe

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# Panel A: perturbation axis, weak probe, seed 123 with CI + 7-seed means
ax = axes[0]
conds = [("rand_head_50", "rand_head_70", "rand_head_90", C_HEAD_R, "o", "random heads"),
         ("rand_ffn_50", "rand_ffn_70", "rand_ffn_90", C_FFN_R, "s", "random FFN"),
         ("mag_head_50", "mag_head_70", None, C_HEAD_M, "^", "mag heads"),
         ("mag_ffn_50", "mag_ffn_70", None, C_FFN_M, "v", "mag FFN")]
xs = [0, 50, 70, 90]
for c50, c70, c90, col, mk, lab in conds:
    pts, errs = [], []
    for x, c in zip(xs[1:], [c50, c70, c90]):
        if c is None:
            pts.append(np.nan); errs.append(np.nan); continue
        a, lo, hi = scf[c]
        pts.append(a); errs.append((hi - lo) / 2)
    pts = np.array(pts, dtype=float)
    ok = ~np.isnan(pts)
    ax.errorbar([0] + [x for x, o in zip(xs[1:], ok) if o],
                [scf["base"][0]] + list(pts[ok]),
                yerr=[[0] + [e for e, o in zip(errs, ok) if o]],
                fmt=mk + "-", color=col, capsize=3, ms=6, lw=1.8, label=lab)
ax.axhline(scf["base"][0], color=C_BASE, lw=1.0, ls=":")
# 7-seed mean markers
seed_means = {"rand_head_50": np.mean([exp1b[f"rand_head_50_s{s}"] for s in [101,202,303,404,505,606,707]]),
              "rand_head_70": np.mean([exp1b[f"rand_head_70_s{s}"] for s in [101,202,303,404,505,606,707]]),
              "rand_head_90": np.mean([exp1b[f"rand_head_90_s{s}"] for s in [101,202,303,404,505,606,707]])}
ax.scatter([50, 70, 90], [seed_means["rand_head_50"], seed_means["rand_head_70"], seed_means["rand_head_90"]],
           marker="*", s=140, color=C_HEAD_R, zorder=5, label="7-seed mean (rand head)")
ax.axhline(0.0095, color="gray", lw=0.8, ls="--")
ax.text(91, 0.0095, "chance", fontsize=8, color="gray", va="center")
ax.set_xlabel("removal level (%)"); ax.set_ylabel("105-way perturbation accuracy (weak probe)")
ax.set_title("A. scFoundation, perturbation axis\n(seed 123, error bar = bootstrap 95% CI)")
ax.legend(fontsize=8, loc="upper left"); ax.set_ylim(0, 0.14)

# Panel B: strong probe bars (seed 123 embeddings)
ax = axes[1]
labels = ["base", "head\n50%", "head\n70%", "head\n90%", "ffn\n90%", "mag_ffn\n70%"]
vals = [e2["scf_base_probes"]["logistic"], lg["rand_head_50_logistic"], lg["rand_head_70_logistic"],
        lg["rand_head_90_logistic"], lg["rand_ffn_90_logistic"], lg["mag_ffn_70_logistic"]]
cols = [C_BASE, C_HEAD_R, C_HEAD_R, C_HEAD_R, C_FFN_R, C_FFN_M]
bars = ax.bar(labels, vals, color=cols, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
ax.axhline(e2["scf_base_probes"]["logistic"], color="black", lw=1.0, ls=":")
ax.axhline(0.0095, color="gray", lw=0.8, ls="--")
ax.set_ylabel("accuracy (logistic strong probe)")
ax.set_title("B. scFoundation, strong-probe check\n(same seed-123 embeddings; no gain at 50–70%)")
ax.set_ylim(0, 0.21)

# Panel C: cell-type axis
ax = axes[2]
for c50, c70, c90, col, mk, lab in [("rand_head_50", "rand_head_70", "rand_head_90", C_HEAD_R, "o", "random heads"),
                                     ("rand_ffn_50", "rand_ffn_70", "rand_ffn_90", C_FFN_R, "s", "random FFN"),
                                     ("mag_head_50", "mag_head_70", None, C_HEAD_M, "^", "mag heads"),
                                     ("mag_ffn_50", "mag_ffn_70", None, C_FFN_M, "v", "mag FFN")]:
    pts, errs = [], []
    for x, c in zip(xs[1:], [c50, c70, c90]):
        if c is None:
            pts.append(np.nan); errs.append(np.nan); continue
        a, lo, hi = ct[c]
        pts.append(a); errs.append((hi - lo) / 2)
    pts = np.array(pts, dtype=float)
    ok = ~np.isnan(pts)
    ax.errorbar([0] + [x for x, o in zip(xs[1:], ok) if o],
                [ct["base"][0]] + list(pts[ok]),
                yerr=[[0] + [e for e, o in zip(errs, ok) if o]],
                fmt=mk + "-", color=col, capsize=3, ms=6, lw=1.8, label=lab)
ax.axhline(ct["base"][0], color=C_BASE, lw=1.0, ls=":")
ax.set_xlabel("removal level (%)"); ax.set_ylabel("7-way cell-type accuracy (group-CV)")
ax.set_title("C. scFoundation, cell-type axis\n(real cost appears only at 90%)")
ax.legend(fontsize=8, loc="lower left"); ax.set_ylim(0.85, 1.0)

fig.tight_layout()
fig.savefig(FIG + "fig2_scfoundation.png", dpi=200)
plt.close(fig)

# ---------------- FIG 3: Geneformer dual-axis ----------------
gf = load("step3_gf_result.json")             # seed 123
gfs = load("exp1_gpu_result.json")["gf_seed_exp"]  # 7 seeds
gfseed = load("step3_gf_seed_result.json")    # s456/s789
gfc = load("exp3b_gf_celltype.json")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
SEEDS7 = [101, 202, 303, 404, 505, 606, 707]
ax = axes[0]
groups = [("base", "base", C_BASE, "o"),
          ("rand_head_50", "head 50%", C_HEAD_R, "s"),
          ("rand_head_70", "head 70%", C_FFN_R, "^"),
          ("rand_head_90", "head 90%", C_FFN_M, "v")]
rng = np.random.RandomState(0)
for i, (key, lab, col, mk) in enumerate(groups):
    xj = i + rng.uniform(-0.12, 0.12)
    vals = [gf[key][0]]
    for s in SEEDS7:
        vals.append(gfs[f"{key}_s{s}"])
    if key in ("base", "rand_head_50", "rand_head_90"):
        for s in (456, 789):
            vals.append(gfseed[f"{key}_s{s}"])
    vals = np.array(vals)
    ax.scatter(np.full(len(vals), xj) + rng.uniform(-0.06, 0.06, len(vals)), vals,
               marker=mk, color=col, s=42, alpha=0.85)
    ax.hlines(vals.mean(), xj - 0.22, xj + 0.22, color=col, lw=2.2)
    ax.text(xj, vals.mean() + 0.004, f"μ={vals.mean():.3f}", ha="center", fontsize=8.5, color=col)
ax.axhline(0.0095, color="gray", lw=0.8, ls="--")
ax.text(3.6, 0.0095, "chance", fontsize=8, color="gray")
ax.set_xticks(range(4)); ax.set_xticklabels([g[1] for g in groups])
ax.set_ylabel("105-way perturbation accuracy")
ax.set_title("A. Geneformer, perturbation axis\n(10 seeds for base/50/90; 8 for head 70;\nhead 90% negative in all)")
ax.set_ylim(0, 0.095)

ax = axes[1]
xpos = np.arange(3); w = 0.36
gf_ct = [gfc["base"], gfc["rand_head_50"], gfc["rand_head_90"]]
scf_ct = [ct["base"][0], ct["rand_head_50"][0], ct["rand_head_90"][0]]
b1 = ax.bar(xpos - w/2, gf_ct, w, color=C_GF, label="Geneformer (trend-level)")
b2 = ax.bar(xpos + w/2, scf_ct, w, color=C_SC_F, label="scFoundation")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", fontsize=9)
ax.set_xticks(xpos); ax.set_xticklabels(["base", "head 50%", "head 90%"])
ax.set_ylabel("7-way cell-type accuracy")
ax.set_title("B. cell-type axis: Geneformer head-sensitive,\nscFoundation head-robust (≤70%)")
ax.legend(fontsize=9); ax.set_ylim(0.7, 1.05)

fig.tight_layout()
fig.savefig(FIG + "fig3_geneformer.png", dpi=200)
plt.close(fig)

# ---------------- FIG 4: no-FM baseline ----------------
e2 = load("exp2_cpu_result.json")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
labels = ["raw expression\n(SVD-256)", "scFoundation", "Geneformer\nV2-104M"]
weak = [e2["nofm_raw_expression"]["centroid_svd256"], e2["scf_base_probes"]["centroid"], e2["gf_base_probes"]["centroid"]]
logi = [np.nan, e2["scf_base_probes"]["logistic"], e2["gf_base_probes"]["logistic"]]
s20 = [e2["nofm_strong20_acc"], e2["scf_strong20_acc"], e2["gf_strong20_acc"]]
xpos = np.arange(3); w = 0.26
ax.bar(xpos - w, weak, w, color="#0072B2", label="weak centroid probe")
ax.bar(xpos, [v if not np.isnan(v) else 0 for v in logi], w, color="#E69F00", label="logistic strong probe")
ax.bar(xpos + w, s20, w, color="#009E73", label="strong-20 subset")
for x, v in zip(xpos - w, weak):
    ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
for x, v in zip(xpos, logi):
    if not np.isnan(v):
        ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
for x, v in zip(xpos + w, s20):
    ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
ax.axhline(0.0095, color="gray", lw=0.8, ls="--")
ax.text(2.45, 0.012, "chance", fontsize=8, color="gray")
ax.set_xticks(xpos); ax.set_xticklabels(labels)
ax.set_ylabel("105-way perturbation accuracy")
ax.set_title("No-FM baseline exceeds both foundation models (weak probe)\nprobe-conditional: scF logistic > raw weak reference")
ax.legend(fontsize=9); ax.set_ylim(0, 0.5)
fig.tight_layout()
fig.savefig(FIG + "fig4_nofm_baseline.png", dpi=200)
plt.close(fig)
print("FIGURES DONE")
