"""Revision item 8: additional uncertainty and operating-point statistics from the stored per-run outputs.

usage: python item8_stats.py REPO_ROOT OUT_JSON
Needs only NumPy. Reads results/ (read-only) and writes one JSON file.

1. Kermany test set (624 images, 431 patients): two-way bootstrap (test patients and runs) of the
   contrasts in Tables 11 and 13; the patient-only intervals of the existing tables are reproduced
   first with the same random stream (check of the procedure).
2. Kermany test set: sensitivity, specificity and AUC with two-way 95% intervals; specificity at 90% and
   95% sensitivity; PR-AUC (average precision), Brier score and ECE (10 equal-width bins) for the
   optimisers (runs 0-19), logistic regression, the backprop MLP and the fine-tuned ResNet-50 (5 seeds).
3. RSNA adults: paired bootstrap over the 20 seeds for selected contrasts (labels and patient IDs of
   RSNA are in the feature cache, not in results/, so the test set cannot be resampled here).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); RES = ROOT / "results"


def load(*dirs):
    runs = {}
    for d in dirs:
        for p in sorted((RES / d / "runs").glob("*/run_*.json")):
            r = json.loads(p.read_text()); runs.setdefault(r["algorithm"], {})[r["run"]] = r
    return runs


def patient_id(name):                      # same rule as src/fpasda/data.py
    name = Path(name).stem
    if name.startswith("person"):
        return name.split("_")[0]
    parts = name.split("-")
    return "-".join(parts[:-1]) if len(parts) > 2 else name


def mcc_rows(P, y):
    tp = (P & y).sum(-1); tn = (~P & ~y).sum(-1); fp = (P & ~y).sum(-1); fn = (~P & y).sum(-1)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)).astype(float)
    return np.divide(tp * tn - fp * fn, den, out=np.zeros(np.shape(tp)), where=den > 0)


def auc(p, y):                              # Mann-Whitney with mid-ranks
    order = np.argsort(p, kind="mergesort"); ps = p[order]
    ranks = np.empty(len(p)); i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def avg_precision(p, y):                   # scikit-learn definition (step-wise, no interpolation)
    order = np.argsort(-p, kind="mergesort"); ps, ys = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]
    tp = np.cumsum(ys)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def spec_at_sens(p, y, target):            # highest specificity among thresholds with sensitivity >= target
    pos = np.sort(p[y])[::-1]; k = int(np.ceil(target * len(pos))) - 1
    t = pos[k]                              # predict positive if p >= t
    return float((p[~y] < t).mean())


q = lambda a: [float(v) for v in np.quantile(a, [0.025, 0.975])]
out = {}

# ------------------------------------------------------------------ Kermany test set
LAB = np.load(RES / "labels.npz"); y = LAB["y_test"].astype(bool)
g = np.array([patient_id(str(f)) for f in LAB["test_files"]])
groups = [np.flatnonzero(g == u) for u in np.unique(g)]
B = 2000
rng = np.random.default_rng(12345)          # same stream as scripts/paper_assets.py
IDX = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
out["kermany"] = {"n_images": int(len(y)), "n_patients": len(groups), "B": B}

cnn = load("cnn_head", "cnn_redesign", "cnn_cma")
ab = load("cnn_redesign_ablation", "cnn_redesign")
proba = lambda runs, a, ids: np.array([runs[a][i]["test_proba"] for i in ids])
ids50, ids20 = list(range(50)), list(range(20))

for a in ["Hybrid", "APH", "LogReg"]:
    assert np.allclose(mcc_rows(proba(cnn, a, ids50) >= 0.5, y), [cnn[a][i]["test"]["mcc"] for i in ids50]), a


def boot_matrix(P):                          # [B, R]: MCC of each run on each patient resample
    return np.array([mcc_rows(P[:, ix], y[ix]) for ix in IDX])


rng2 = np.random.default_rng(2026)


def contrasts(runs, pairs, ids):
    M = {a: boot_matrix(proba(runs, a, ids) >= 0.5) for a in set(sum(map(list, pairs), []))}
    R = len(ids); RUNIDX = rng2.integers(0, R, (B, R))   # runs resampled jointly for both methods (paired seeds)
    res = []
    for x, z in pairs:
        obs = mcc_rows(proba(runs, x, ids) >= 0.5, y).mean() - mcc_rows(proba(runs, z, ids) >= 0.5, y).mean()
        d_pat = M[x].mean(1) - M[z].mean(1)
        D = M[x] - M[z]
        d_two = np.take_along_axis(D, RUNIDX, 1).mean(1)
        dr = mcc_rows(proba(runs, x, ids) >= 0.5, y) - mcc_rows(proba(runs, z, ids) >= 0.5, y)
        d_run = dr[RUNIDX].mean(1)
        res.append({"x": x, "vs": z, "delta": float(obs), "ci_patients": q(d_pat), "ci_runs": q(d_run),
                    "ci_two_way": q(d_two)})
    return res


out["table_bootstrap"] = contrasts(cnn, [("APH", "GA"), ("APH", "L-SHADE"), ("L-SHADE", "GA"), ("Hybrid", "SDA"),
                                         ("Hybrid", "FPA"), ("LogReg", "L-SHADE"), ("MLP-Adam", "APH"),
                                         ("Memetic-APH", "MLP-Adam")], ids50)
out["text_contrasts"] = contrasts(cnn, [("sep-CMA-ES", "DE"), ("sep-CMA-ES", "Hybrid")], ids50)
out["table_ablation"] = contrasts(ab, [(a, "APH") for a in ["APH-uniform-ops", "APH-no-crossover", "APH-plant-only",
                                                             "L-SHADE", "OpenAI-ES", "ZO-SGD"]], ids20)

# operating characteristics
models = {a: proba(cnn, a, ids20) for a in ["FPA", "SDA", "Hybrid", "PSO", "GA", "APH", "L-SHADE", "sep-CMA-ES"]}
models["LogReg"] = proba(cnn, "LogReg", ids20[:1])
models["MLP-Adam"] = proba(cnn, "MLP-Adam", ids20)
ft = [json.loads((RES / "finetune_resnet50" / f"seed_{s}.json").read_text()) for s in range(5)]
models["Fine-tuned ResNet-50"] = np.array([f["test_proba"] for f in ft])
for f in ft:
    assert abs(mcc_rows(np.array(f["test_proba"]) >= 0.5, y) - f["test"]["mcc"]) < 1e-9

ops = {}
for a, P in models.items():
    R = len(P); RUNIDX = rng2.integers(0, R, (B, R))
    per = {"sens": lambda p, yy: (p[yy] >= 0.5).mean(), "spec": lambda p, yy: (p[~yy] < 0.5).mean(), "auc": auc}
    row = {"runs": R}
    for k, f in per.items():
        obs = np.array([f(p, y) for p in P])
        bm = np.array([[f(p[ix], y[ix]) for p in P] for ix in IDX])
        row[k] = float(obs.mean()); row[k + "_ci"] = q(np.take_along_axis(bm, RUNIDX, 1).mean(1))
    for t in (0.90, 0.95):
        obs = np.array([spec_at_sens(p, y, t) for p in P])
        bm = np.array([[spec_at_sens(p[ix], y[ix], t) for p in P] for ix in IDX])
        row[f"spec_at_{int(t*100)}"] = float(obs.mean()); row[f"spec_at_{int(t*100)}_ci"] = q(np.take_along_axis(bm, RUNIDX, 1).mean(1))
    row["pr_auc"] = float(np.mean([avg_precision(p, y) for p in P]))
    row["brier"] = float(np.mean([np.mean((p - y) ** 2) for p in P]))
    row["ece"] = float(np.mean([ece(p, y) for p in P]))
    row["mcc"] = float(mcc_rows(P >= 0.5, y).mean())
    ops[a] = row
    print(a, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("_ci")})
out["operating"] = ops

# ------------------------------------------------------------------ RSNA adults: bootstrap over paired seeds
rs = load("rsna_adult"); rng3 = np.random.default_rng(7)
mcc_r = lambda a: np.array([rs[a][i]["test"]["mcc"] for i in range(20)])
RI = rng3.integers(0, 20, (10000, 20))
out["rsna_seed_contrasts"] = []
for x, z in [("APH", "L-SHADE"), ("Hybrid", "SDA"), ("Hybrid", "FPA"), ("sep-CMA-ES", "Hybrid"), ("Hybrid-reinit", "Hybrid"), ("Hybrid", "DE"),
             ("LogReg", "L-SHADE"), ("MLP-Adam", "L-SHADE")]:
    d = mcc_r(x) - mcc_r(z)
    out["rsna_seed_contrasts"].append({"x": x, "vs": z, "delta": float(d.mean()), "ci_runs": q(d[RI].mean(1)),
                                       "ci90_runs": [float(v) for v in np.quantile(d[RI].mean(1), [0.05, 0.95])],
                                       "wins": int((d > 0).sum())})

OUT.write_text(json.dumps(out, indent=1))
for k in ("table_bootstrap", "text_contrasts", "table_ablation", "rsna_seed_contrasts"):
    print(k)
    for r in out[k]:
        print("  ", {kk: (np.round(v, 3).tolist() if not isinstance(v, str) else v) for kk, v in r.items()})
