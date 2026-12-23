import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = "/home/ubuntu/bior/work/figures/"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

# ---- Panel 1: pipeline flow ----
ax1.set_title("A. Protocol pipeline", fontsize=12, pad=12)
stages = [
    ("Datasets", "Norman GSE133344\n3,650 cells / 105 perturb.\nGSE131907\n1,750 cells / 7 types\nGSE161824\n~2,940 cells / 98 variants"),
    ("scFM embedding", "scFoundation 119.25M\nGeneformer V2-104M\n(same input, same\nfrozen forward pass)"),
    ("Structured\nweight removal", "attention heads / FFN channels\nrandom or magnitude (||W||^2)\n50 / 70 / 90%\nselection seeds x10"),
    ("Dual-probe read-out", "weak: centroid PCA-256\nstrong: logistic\n5-fold CV + 500x bootstrap\nno-FM reference (raw expr.)"),
]
xs = [0.02, 0.27, 0.52, 0.77]
cols = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
for (title, body), x, c in zip(stages, xs, cols):
    box = FancyBboxPatch((x, 0.12), 0.21, 0.76, boxstyle="round,pad=0.012",
                         fc=c, alpha=0.13, ec=c, lw=1.6)
    ax1.add_patch(box)
    ax1.text(x + 0.105, 0.82, title, ha="center", va="center", fontsize=10.5, weight="bold", color=c)
    ax1.text(x + 0.105, 0.47, body, ha="center", va="center", fontsize=8.3, color="#222222")
for x in xs[:-1]:
    ax1.add_patch(FancyArrowPatch((x + 0.225, 0.5), (x + 0.255, 0.5),
                                  arrowstyle="-|>", mutation_scale=16, color="#444444", lw=1.6))
ax1.text(0.5, 0.045, "pre-registered (v1 -> v6.2, deviations logged) | zeroing != physical removal; no retraining",
         ha="center", fontsize=8, color="#666666", style="italic")
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

# ---- Panel 2: model x task x module matrix ----
ax2.set_title("B. Sensitivity matrix (what was measured)", fontsize=12, pad=12)
models = ["scFoundation\n(119.25M)", "Geneformer\nV2-104M"]
tasks = ["perturbation identity\n(105-way, Norman)", "cell type\n(7-way, GSE131907)"]
modules = ["heads\nrand 50/70/90", "heads\nmag 50/70", "FFN\nrand 50/70/90", "FFN\nmag 50/70"]
# cell fill: 1 = full sweep+seeds, 0.6 = quick arm
# cell order: (scF-pert, scF-ct, GF-pert, GF-ct)
shades = [1.0, 1.0, 1.0, 0.6]
texts = ["10 seeds\n+ dual probe", "s123 + seed\ncheck on 90%", "10 seeds\n+ dual probe", "quick arm\n(trend-level)"]
cmap = {1.0: ("#009E73", 0.75), 0.6: ("#E69F00", 0.75)}
for k in range(4):
    i, j = k // 2, k % 2
    col, alpha = cmap[shades[k]]
    x0, y0 = j * 1.02 + 0.02, (1 - i) * 0.98 + 0.06
    ax2.add_patch(FancyBboxPatch((x0, y0), 0.94, 0.86, boxstyle="round,pad=0.01",
                                 fc=col, alpha=alpha, ec="#555555", lw=1.0))
    ax2.text(x0 + 0.47, y0 + 0.45, texts[k], ha="center", va="center",
             fontsize=8.2, color="white")
ax2.set_xlim(0, 2.08); ax2.set_ylim(0, 2.1)
ax2.set_xticks([0.51, 1.53]); ax2.set_xticklabels(tasks, fontsize=9)
ax2.set_yticks([1.53, 0.55]); ax2.set_yticklabels(["perturbation\naxis", "cell-type\naxis"], fontsize=9)
ax2.tick_params(length=0)
ax2.text(1.02, 2.02, "cell text = seed coverage; module coverage (heads/FFN x random/mag) per panel A",
         ha="center", fontsize=8, color="#666666")
ax2.text(1.02, -0.14, "green = full sweep + seed replication | orange = reduced arm | grey = not run",
         ha="center", fontsize=8, color="#666666")

fig.tight_layout()
fig.savefig(FIG + "fig1_protocol.png", dpi=200)
from PIL import Image
im = Image.open(FIG + "fig1_protocol.png")
print("FIG1 DONE", im.size)
