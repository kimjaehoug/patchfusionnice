"""Rate-level row for the ICU-definition / death-time sensitivity analysis (extends time_sens_eval.py; original untouched).
Writes results/rev/time_sens_rate_W.json and paper/notes/rev_time_sens_rate.md. Usage: python rev_time_sens_rate.py [device]"""
import json, sys
import numpy as np
import train as T
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
S = (2, 3, 4, 5, 6)
EPS = ["y24", "y48", "y168", "yhosp"]
MODELS = {"backbone": "W_base", "generic": "W_gen", "rate": "W_thinH", "proposed": "W_propH"}
PAIRS = [("rate", "backbone"), ("proposed", "backbone"), ("rate", "generic"), ("proposed", "generic"), ("proposed", "rate")]
VARIANTS = {"default": "hallym_dyn", "K6": "hallym_K6_dyn", "K10": "hallym_K10_dyn", "noon": "hallym_noon_dyn", "eod": "hallym_eod_dyn"}
d = T.load("mimic_dyn"); st = T.fit_stats(d["x"])
thr = {g: float(np.quantile((lambda o: o[~np.isnan(o)])(np.nanmean([np.load(f"{T.ROOT}/results/preds/{t}_s{s}.npz")["oof"] for s in S], 0)[:, 0]), 0.9))
       for g, t in MODELS.items()}
out = {}
for v, name in VARIANTS.items():
    h = T.load(name)
    P = {g: np.mean([frozen_preds(f"{t}_s{s}", h, st, dev) for s in S], 0) for g, t in MODELS.items()}
    idx = list(boot_idx(h["subject_id"], 1000, np.random.RandomState(0)))
    r = {"n": int(len(h["y24"])), "stays": int(len(np.unique(h["stay_id"]))), "events": {ep: int(h[ep].sum()) for ep in EPS}}
    for j, ep in enumerate(EPS):
        y = h[ep]
        ii = [i for i in idx if 0 < y[i].sum() < len(i)]
        r[ep] = {g: [A(y, P[g][:, j]), AP(y, P[g][:, j]), float(y.sum() / P[g][:, j].sum())] for g in MODELS}
        for mn, f in (("auroc", A), ("auprc", AP)):
            B = {g: boot_metric(f, y, P[g][:, j], ii) for g in MODELS}
            for a, b in PAIRS:
                r[ep][f"d_{mn}_{a}_{b}"] = [f(y, P[a][:, j]) - f(y, P[b][:, j]), *np.percentile(B[a] - B[b], [2.5, 97.5]).tolist()]
    y = h["y24"]
    r["deployable10"] = {g: {"alert_rate": float((P[g][:, 0] >= thr[g]).mean()),
                             "sensitivity": float(((P[g][:, 0] >= thr[g]) & (y == 1)).sum() / max(y.sum(), 1)),
                             "ppv": float(((P[g][:, 0] >= thr[g]) & (y == 1)).sum() / max((P[g][:, 0] >= thr[g]).sum(), 1))} for g in MODELS}
    out[v] = r
    print(v, r["n"], r["stays"], r["events"]["y24"], r["y24"]["d_auroc_rate_backbone"], r["y24"]["d_auroc_proposed_backbone"], flush=True)
json.dump(out, open(f"{T.ROOT}/results/rev/time_sens_rate_W.json", "w"), indent=1, default=float)

c = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
L = ["# Rate-level row in the ICU-definition / death-time sensitivity (Hallym)", "",
     "Frozen five-seed W models (backbone W_base, rate W_thinH, proposed W_propH), no retraining; patient-cluster bootstrap B=1000, RandomState(0); 95% percentile CI. Aggregates only.", ""]
hdr = "| variant | n / stays / 24-h events | 24-h AUROC backbone | rate | proposed | rate-backbone dAUROC | proposed-backbone dAUROC |"
for ep, lab in (("y24", "24 h"), ("y48", "48 h")):
    L += [f"## {lab}", "", f"| variant | n / stays / 24-h events | {lab} AUROC backbone | rate | proposed | rate-backbone dAUROC [CI] | proposed-backbone dAUROC [CI] |", "|---|---|---|---|---|---|---|"]
    for v, r in out.items():
        e = r[ep]
        L.append(f"| {v} | {r['n']:,} / {r['stays']:,} / {r['events']['y24']:,} | {e['backbone'][0]:.3f} | {e['rate'][0]:.3f} | {e['proposed'][0]:.3f} | {c(e['d_auroc_rate_backbone'])} | {c(e['d_auroc_proposed_backbone'])} |")
    L.append("")
open(f"{T.ROOT}/paper/notes/rev_time_sens_rate.md", "w").write("\n".join(L))

old = json.load(open(f"{T.ROOT}/results/time_sens_W.json"))
mx = 0
for v in out:
    for ep in EPS:
        for k in range(3):
            mx = max(mx, abs(out[v][ep]["d_auroc_proposed_backbone"][k] - old[v][ep]["d_auroc"][k]), abs(out[v][ep]["d_auprc_proposed_backbone"][k] - old[v][ep]["d_auprc"][k]))
print("max abs diff vs time_sens_W.json (points+CI):", mx)
