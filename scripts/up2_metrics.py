#!/usr/bin/env python3
"""up2_metrics: accuracy + macro-F1 + balanced accuracy with class-level bootstrap
for BioRSC perturbation & cell-type ablation embeddings (weak centroid / strong logistic).
Writes /home/ubuntu/BioRSC/gates/up2_metrics.json incrementally after every row.
Boundaries: CPU only, creates ONLY new up2_* files.
"""
import os, sys, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.exceptions import ConvergenceWarning

W = "/home/ubuntu/bior/work/"
GATES = "/home/ubuntu/BioRSC/gates/up2_metrics.json"
PRED = W + "up2_preds.npz"
N_BOOT = 500
T0 = time.time()
CPU0 = time.process_time()

def l2(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

def prep(Cemb):
    """Published protocol: StandardScaler -> PCA-256 (rs=0) fit on the full embedding matrix."""
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    return Z

def save_json(obj):
    tmp = GATES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, GATES)

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

# ---------------- metrics ----------------
def point_metrics(y, yp, classes):
    y = np.asarray(y, dtype=str); yp = np.asarray(yp, dtype=str)
    acc = float((y == yp).mean())
    rec = recall_score(y, yp, labels=classes, average=None, zero_division=0)
    prec = precision_score(y, yp, labels=classes, average=None, zero_division=0)
    f1c = f1_score(y, yp, labels=classes, average=None, zero_division=0)
    bal = float(rec.mean())
    mf1 = float(f1c.mean())
    mp = float(prec.mean())
    return acc, mf1, bal, rec, prec, f1c, mp

def bootstrap_pair(y, yp, classes, n=N_BOOT, seed=0):
    """Returns CIs under two class-level bootstrap variants.
    A = published-protocol variant (per[m].mean() with np.isin collapse of duplicate class draws) -> anchor-reproducing.
    B = standard weighted cluster bootstrap (draw 105 classes with replacement, average per-class metric over draws).
    The same class draw drives all three metrics within a replicate.
    """
    y = np.asarray(y, dtype=str); yp = np.asarray(yp, dtype=str)
    classes = np.asarray(classes)
    acc, mf1, bal, rec, prec, f1c, mp = point_metrics(y, yp, classes)
    A = {"acc": [], "macro_f1": [], "balanced_acc": []}
    rng = np.random.RandomState(seed)
    for _ in range(n):
        c = rng.choice(classes, size=len(classes), replace=True)
        m = np.isin(y, c)
        yt, ypt = y[m], yp[m]
        cl = np.unique(yt)
        rec_s = recall_score(yt, ypt, labels=cl, average=None, zero_division=0)
        f1_s = f1_score(yt, ypt, labels=cl, average=None, zero_division=0)
        A["acc"].append(float((yt == ypt).mean()))
        A["balanced_acc"].append(float(rec_s.mean()))
        A["macro_f1"].append(float(f1_s.mean()))
    B = {"acc": [], "macro_f1": [], "balanced_acc": []}
    rng = np.random.RandomState(seed)
    for _ in range(n):
        idx = rng.choice(len(classes), size=len(classes), replace=True)
        B["balanced_acc"].append(float(rec[idx].mean()))
        B["acc"].append(float(rec[idx].mean()))   # uniform 30/class -> per-class recall == per-class accuracy
        B["macro_f1"].append(float(f1c[idx].mean()))

    def pct(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "acc": acc, "macro_f1": mf1, "balanced_acc": bal,
        "acc_ci": pct(A["acc"]), "macro_f1_ci": pct(A["macro_f1"]), "balanced_acc_ci": pct(A["balanced_acc"]),
        "acc_ci_weighted": pct(B["acc"]), "macro_f1_ci_weighted": pct(B["macro_f1"]),
        "balanced_acc_ci_weighted": pct(B["balanced_acc"]),
        "rec": rec, "prec": prec, "f1c": f1c, "macro_precision": mp,
    }

def per_class_summary(classes, rec, prec, f1c, top_worst=5):
    rec = np.asarray(rec); classes = np.asarray(classes)
    order = np.argsort(rec, kind="stable")
    worst = {}
    for i in order[:top_worst]:
        worst[str(classes[i])] = round(float(rec[i]), 4)
    best = {}
    for i in order[-3:][::-1]:
        best[str(classes[i])] = round(float(rec[i]), 4)
    return {
        "mean": round(float(rec.mean()), 4),
        "sd": round(float(rec.std()), 4),
        "median": round(float(np.median(rec)), 4),
        "min": round(float(rec.min()), 4),
        "max": round(float(rec.max()), 4),
        "n_zero_recall_classes": int((rec == 0).sum()),
        "n_never_predicted_classes": int((prec == 0).sum()),
        "worst5": worst,
        "best3": best,
    }

# ---------------- CV predictors ----------------
def preds_centroid(Zl2, y, splits):
    pred = np.empty(len(y), dtype=object)
    for tr, te in splits:
        tr = np.asarray(tr); te = np.asarray(te)
        cc = np.array(sorted(set(y[tr])))
        M = np.stack([Zl2[tr][y[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred[te] = cc[(Zl2[te] @ M.T).argmax(1)]
    return pred

def preds_logistic(Z, y, splits):
    pred = np.empty(len(y), dtype=object)
    nconv = 0
    for tr, te in splits:
        tr = np.asarray(tr); te = np.asarray(te)
        clf = LogisticRegression(C=1.0, max_iter=2000)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            clf.fit(Z[tr], y[tr])
            nconv += int(sum(issubclass(w.category, ConvergenceWarning) for w in ws))
        pred[te] = clf.predict(Z[te])
    return pred, nconv

# ---------------- main data ----------------
def main():
    rows = []
    state = {}
    if os.path.exists(GATES):
        try:
            state = json.load(open(GATES))
            rows = state.get("rows", [])
        except Exception:
            state, rows = {}, []

    doc = {
        "task": "up2_metrics",
        "status": "stage1_anchor",
        "generated_utc": now(),
        "protocol": {
            "preprocessing": "StandardScaler -> PCA(256, random_state=0) fit on the full embedding matrix, then subset to task cells",
            "weak_probe": "cosine nearest-centroid (L2-normalised PCA-256), StratifiedKFold(5, shuffle=True, random_state=0) [published anchor protocol]",
            "weak_probe_alt_seed": "same centroid with StratifiedKFold random_state=123 (reported as secondary)",
            "strong_probe": "LogisticRegression(C=1.0, max_iter=2000) on PCA-256, StratifiedKFold(5, shuffle=True, random_state=123)",
            "bootstrap": "class-level bootstrap 500x, rs=0; primary = published-protocol variant (mean over cells whose true class is among the sampled classes, unique-collapse via isin); secondary = weighted cluster bootstrap over per-class metrics",
            "balanced_acc": "sklearn balanced_accuracy_score == mean per-class recall",
            "macro_f1": "sklearn f1_score(average='macro', labels=all true classes, zero_division=0)",
            "perturbation_task": "pert cells only (3150 = 105 classes x 30), chance 1/105",
            "celltype_task": "1750 cells, 7 classes x 250, StratifiedGroupKFold(5, shuffle=True, random_state=0) grouped by Sample (sample-grouped CV used on this axis)",
        },
        "sanity_anchors": {},
        "rows": rows,
    }

    d = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
    C = d["C"].astype(np.float32); lab = d["labels"].astype(str); typ = d["types"].astype(str)
    pert = typ == "pert"
    lp = lab[pert]
    pclasses = np.array(sorted(set(lp)))

    pred_store = {}
    if os.path.exists(PRED):
        try:
            pred_store = dict(np.load(PRED, allow_pickle=True))
        except Exception:
            pred_store = {}

    def have(model, cond, probe, axis="perturbation"):
        for r in rows:
            if r.get("axis") == axis and r.get("model") == model and r.get("condition") == cond and r.get("probe") == probe:
                return True
        return False

    def add_row(key, axis, model, cond, probe, y, yp, cv_desc, extra=None):
        classes = np.array(sorted(set(y)))
        bs = bootstrap_pair(y, yp, classes)
        acc, mf1, bal = bs["acc"], bs["macro_f1"], bs["balanced_acc"]
        row = {
            "axis": axis, "model": model, "condition": cond, "probe": probe,
            "n_cells": int(len(y)), "n_classes": int(len(classes)), "cv": cv_desc,
            "acc": round(acc, 6), "acc_ci": [round(x, 6) for x in bs["acc_ci"]],
            "macro_f1": round(mf1, 6), "macro_f1_ci": [round(x, 6) for x in bs["macro_f1_ci"]],
            "balanced_acc": round(bal, 6), "balanced_acc_ci": [round(x, 6) for x in bs["balanced_acc_ci"]],
            "acc_ci_weighted": [round(x, 6) for x in bs["acc_ci_weighted"]],
            "macro_f1_ci_weighted": [round(x, 6) for x in bs["macro_f1_ci_weighted"]],
            "balanced_acc_ci_weighted": [round(x, 6) for x in bs["balanced_acc_ci_weighted"]],
            "gap_macroF1_minus_acc": round(mf1 - acc, 6),
            "macro_precision": round(bs["macro_precision"], 6),
            "per_class_recall": per_class_summary(classes, bs["rec"], bs["prec"], bs["f1c"]),
        }
        if extra:
            row.update(extra)
        rows.append(row)
        pred_store[key] = np.array(yp, dtype=str)
        np.savez_compressed(PRED, **pred_store)
        doc["rows"] = rows
        doc["runtime"] = {"cpu_seconds": round(time.process_time() - CPU0, 1),
                          "wall_seconds": round(time.time() - T0, 1)}
        save_json(doc)
        print(f"[{now()}] {key}: acc={acc:.4f} f1={mf1:.4f} bal={bal:.4f} "
              f"accCI=[{bs['acc_ci'][0]:.4f},{bs['acc_ci'][1]:.4f}] "
              f"f1CI=[{bs['macro_f1_ci'][0]:.4f},{bs['macro_f1_ci'][1]:.4f}] cpu={doc['runtime']['cpu_seconds']}s", flush=True)
        return row

    # ---------------- STAGE 1: sanity anchors (scF base centroid, GF base centroid) ----------------
    def anchor_scf():
        Z = l2(prep(C))[pert]
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        yp = preds_centroid(Z, lp, skf.split(Z, lp))
        bs = bootstrap_pair(lp, yp, pclasses)
        return yp, bs

    yp_scf0, bs_scf0 = anchor_scf()
    scf_ok = abs(bs_scf0["acc"] - 0.08888888888888889) <= 0.003
    doc["sanity_anchors"]["scf_pert_base_centroid"] = {
        "acc": round(bs_scf0["acc"], 6), "expected": 0.0889,
        "delta": round(bs_scf0["acc"] - 0.0889, 6), "pass": bool(scf_ok),
        "acc_ci": [round(x, 6) for x in bs_scf0["acc_ci"]],
        "macro_f1": round(bs_scf0["macro_f1"], 6), "balanced_acc": round(bs_scf0["balanced_acc"], 6),
    }
    print("ANCHOR scF base centroid acc", round(bs_scf0["acc"], 6), "pass", scf_ok, flush=True)

    Zg = l2(prep(np.load(W + "gf_base_emb.npy").astype(np.float32)))[pert]
    skf0 = StratifiedKFold(5, shuffle=True, random_state=0)
    yp_gf0 = preds_centroid(Zg, lp, skf0.split(Zg, lp))
    bs_gf0 = bootstrap_pair(lp, yp_gf0, pclasses)
    gf_ok = abs(bs_gf0["acc"] - 0.06666666666666667) <= 0.003
    ci_ok = (abs(bs_gf0["acc_ci"][0] - 0.05182193732193732) < 5e-4 and
             abs(bs_gf0["acc_ci"][1] - 0.08) < 5e-4)
    doc["sanity_anchors"]["gf_pert_base_centroid"] = {
        "acc": round(bs_gf0["acc"], 6), "expected": 0.0667,
        "delta": round(bs_gf0["acc"] - 0.0667, 6), "pass": bool(gf_ok),
        "acc_ci": [round(x, 6) for x in bs_gf0["acc_ci"]],
        "expected_ci": [0.0518, 0.0800], "ci_reproduced": bool(ci_ok),
        "macro_f1": round(bs_gf0["macro_f1"], 6), "balanced_acc": round(bs_gf0["balanced_acc"], 6),
    }
    print("ANCHOR GF base centroid acc", round(bs_gf0["acc"], 6), "ci", bs_gf0["acc_ci"], "ci_ok", ci_ok, flush=True)
    doc["status"] = "stage1_anchor" if (scf_ok and gf_ok and ci_ok) else "stage1_ANCHOR_FAIL"
    doc["runtime"] = {"cpu_seconds": round(time.process_time() - CPU0, 1),
                      "wall_seconds": round(time.time() - T0, 1)}
    save_json(doc)

    # ---------------- STAGE 2: perturbation axis ----------------
    PERT = {
        "scf": {"base": None,
                "rand_head_50": "compress_rand_head_50.npy",
                "rand_head_70": "compress_rand_head_70.npy",
                "rand_head_90": "compress_rand_head_90.npy"},
        "gf": {"base": "gf_base_emb.npy",
               "rand_head_50": "gf_rand_head_50.npy",
               "rand_head_70": "gf_rand_head_70.npy",
               "rand_head_90": "gf_rand_head_90.npy"},
    }
    for model in ["scf", "gf"]:
        for cond, fn in PERT[model].items():
            Ce = C if fn is None else np.load(W + fn).astype(np.float32)
            Zall = prep(Ce)
            Zp = Zall[pert]
            # centroid (published seed 0, anchor-reproducing)
            if not have(model, cond, "centroid"):
                Zl2 = l2(Zall)[pert]
                yp = preds_centroid(Zl2, lp, StratifiedKFold(5, shuffle=True, random_state=0).split(Zl2, lp))
                add_row(f"{model}_{cond}_centroid", "perturbation", model, cond, "centroid", lp, yp,
                        "StratifiedKFold(5, shuffle=True, rs=0)")
            # centroid alt seed 123 (secondary)
            if not have(model, cond, "centroid_seed123"):
                Zl2 = l2(Zall)[pert]
                yp = preds_centroid(Zl2, lp, StratifiedKFold(5, shuffle=True, random_state=123).split(Zl2, lp))
                add_row(f"{model}_{cond}_centroid_s123", "perturbation", model, cond, "centroid_seed123", lp, yp,
                        "StratifiedKFold(5, shuffle=True, rs=123)", {"secondary": True})
            # logistic (seed 123, per spec)
            if not have(model, cond, "logistic"):
                t0 = time.time()
                yp, nconv = preds_logistic(Zp, lp, StratifiedKFold(5, shuffle=True, random_state=123).split(Zp, lp))
                add_row(f"{model}_{cond}_logistic", "perturbation", model, cond, "logistic", lp, yp,
                        "StratifiedKFold(5, shuffle=True, rs=123); LogisticRegression(C=1.0, max_iter=2000)",
                        {"convergence_warnings": nconv, "fit_seconds": round(time.time() - t0, 1)})

    doc["status"] = "stage2_perturbation"
    save_json(doc)
    print("STAGE2 DONE", flush=True)

    # ---------------- STAGE 3: cell-type axis (base + 90% head) ----------------
    CT = {
        "scf": {"base": "step2_base_emb.npy", "rand_head_90": "step2_rand_head_90.npy"},
        "gf": {"base": "gf_celltype_base_emb.npy",
               "rand_head_90_s101": "gf_celltype_rand_head_90_s101.npy",
               "rand_head_90_s456": "gf_celltype_rand_head_90_s456.npy",
               "rand_head_90_s789": "gf_celltype_rand_head_90_s789.npy"},
    }
    if "--no-celltype" not in sys.argv:
        lab_df = pd.read_csv(W + "step2_subset_labels.csv")
        ctl = lab_df["Cell_type.refined"].astype(str).values
        grp = lab_df["Sample"].astype(str).values
        for model in ["scf", "gf"]:
            for cond, fn in CT[model].items():
                Ce = np.load(W + fn).astype(np.float32)
                assert Ce.shape[0] == len(ctl), (fn, Ce.shape, len(ctl))
                Zall = prep(Ce)
                splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Zall, ctl, groups=grp))
                if not have(model, cond, "centroid", axis="celltype"):
                    Zl2 = l2(Zall)
                    yp = preds_centroid(Zl2, ctl, splits)
                    add_row(f"{model}_{cond}_celltype_centroid", "celltype", model, cond, "centroid", ctl, yp,
                            "StratifiedGroupKFold(5, shuffle=True, rs=0) grouped by Sample")
                if not have(model, cond, "logistic", axis="celltype"):
                    t0 = time.time()
                    yp, nconv = preds_logistic(Zall, ctl, splits)
                    add_row(f"{model}_{cond}_celltype_logistic", "celltype", model, cond, "logistic", ctl, yp,
                            "StratifiedGroupKFold(5, shuffle=True, rs=0) grouped by Sample; LogisticRegression(C=1.0, max_iter=2000)",
                            {"convergence_warnings": nconv, "fit_seconds": round(time.time() - t0, 1)})

    doc["runtime"] = {"cpu_seconds": round(time.process_time() - CPU0, 1),
                      "wall_seconds": round(time.time() - T0, 1)}
    doc["status"] = "complete"
    save_json(doc)
    print("ALL DONE", doc["runtime"], flush=True)

if __name__ == "__main__":
    main()
