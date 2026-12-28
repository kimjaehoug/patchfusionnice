"""Revision analysis: frozen models on Hallym patients older than 80 (AGE_MIN=81), no retraining, no recalibration.
Cohort/tensor: rev_extract_hallym_age.py (AGE_MIN=81, PF_SUFFIX=_age81, PF_HOURS=72) + build_dynamic.py hallym_age81.
Models: five-seed (s2..s6) mean ensembles W_base, W_gen, W_rwH, W_thinH, W_propH (profiles from the 18-80 cohort).
Outputs: results/rev/hallym_age81_W.json, paper/notes/rev_hallym_age81.md. Only aggregates are written.
Usage (from src/): ~/.venv/bin/python rev_hallym_age_eval.py [B]
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import train as T
from eval_hallym import frozen_preds, boot_idx
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

t_start = time.time()
ROOT = T.ROOT
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = (2, 3, 4, 5, 6)
EPS = ["y24", "y48", "y168", "yhosp"]
MODELS = {"backbone": "W_base", "generic": "W_gen", "reweight": "W_rwH", "rate": "W_thinH", "three": "W_propH"}
CONTRASTS = {"rate-backbone": ("rate", "backbone"), "three-backbone": ("three", "backbone"), "three-rate": ("three", "rate"),
             "rate-generic": ("rate", "generic"), "three-generic": ("three", "generic")}
free = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else 0
dev = "cuda" if free >= 2.0 else "cpu"
dev = "cpu"        # the GPUs are shared with running vLLM jobs; 5 x 5 small models run comfortably on CPU
print("device", dev, f"(cuda free {free:.2f} GiB)", flush=True)


def calib(y, p):                                   # copied from clinical_utility.py
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    b = np.zeros(2)
    X = np.c_[np.ones_like(lp), lp]
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - mu); H = (X * (mu * (1 - mu))[:, None]).T @ X
        b = b + np.linalg.solve(H + 1e-9 * np.eye(2), g)
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return {"intercept": float(a), "slope": float(b[1]), "brier": float(np.mean((p - y) ** 2)), "oe": float(y.sum() / p.sum())}


stats = T.fit_stats(T.load("mimic_dyn")["x"])
ext = T.load("hallym_age81_dyn")
orig = T.load("hallym_dyn")
N = len(ext["stay_id"])
print("over-80 samples", N, "stays", len(np.unique(ext["stay_id"])), flush=True)


def ens(tag, d):
    return np.mean([frozen_preds(f"{tag}_s{s}", d, stats, dev) for s in SEEDS], 0)


P = {}
for g, tag in MODELS.items():
    P[g] = ens(tag, ext)
    print(" over-80", g, tag, round(time.time() - t_start), "s", flush=True)
# original 18-80 cohort: cached ensembles for four models, W_rwH computed here; W_base recomputed as a consistency check
HP = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
O = {g: HP[tag] for g, tag in MODELS.items() if tag in HP}
O["reweight"] = ens("W_rwH", orig)
chk = np.abs(ens("W_base", orig) - O["backbone"]).max()
print("cache consistency (W_base recomputed vs cached, max abs diff)", chk, flush=True)

# ---------- cohort descriptives / overlap (counts only)
c81 = pd.read_parquet(f"{ROOT}/data/hallym_age81_cohort72.parquet")
c18 = pd.read_parquet(f"{ROOT}/data/hallym_cohort72.parquet")
overlap = {"over80_patients": int(c81["subject_id"].nunique()), "age18_80_patients": int(c18["subject_id"].nunique()),
           "patients_in_both": int(len(set(c81["subject_id"]) & set(c18["subject_id"]))),
           "stays_in_both": int(len(set(c81["stay_id"]) & set(c18["stay_id"])))}
desc = {"stays": int(len(c81)), "age_median": float(c81["age"].median()),
        "age_iqr": [float(x) for x in c81["age"].quantile([.25, .75])], "age_max": float(c81["age"].max()),
        "hosp_deaths": int(c81["t_death_h"].notna().sum()),
        "per_site_stays": {k[-3:]: int(v) for k, v in c81["hospital"].value_counts().items()}}
print(overlap, desc, flush=True)

# ---------- metrics on over-80
out = {"config": {"B": B, "device": dev, "seeds": list(SEEDS), "models": MODELS, "ensemble": "mean over seeds"},
       "funnel_overlap": overlap, "cohort": desc, "over80": {}, "pooled": {}, "timemi": {}}
rs = np.random.RandomState(0)
subj = ext["subject_id"].astype(str)
idx = list(boot_idx(subj, B, rs))
cnt = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]"


def evaluate(d, Pm, idx, eps, tag):
    res = {}
    for e in eps:
        j = EPS.index(e)
        y = d[e].astype(int)
        r = {"samples": int(len(y)), "stays": int(len(np.unique(d["stay_id"]))), "events": int(y.sum()),
             "stays_with_event": int(len(np.unique(d["stay_id"][y == 1]))), "models": {}, "diff": {}}
        bs = {g: [] for g in MODELS}
        for ii in idx:
            yb = y[ii]
            if not 0 < yb.sum() < len(yb):
                continue
            for g in MODELS:
                bs[g].append((A(yb, Pm[g][ii, j]), AP(yb, Pm[g][ii, j])))
        # bootstrap arrays are aligned because every resample is valid unless it has no event / no non-event
        n_ok = len(bs["backbone"])
        for g in MODELS:
            p = Pm[g][:, j]
            b = np.array(bs[g])
            r["models"][g] = {"auroc": float(A(y, p)), "auroc_ci": np.percentile(b[:, 0], [2.5, 97.5]).tolist(),
                              "auprc": float(AP(y, p)), "auprc_ci": np.percentile(b[:, 1], [2.5, 97.5]).tolist(), **calib(y, p),
                              "mean_pred": float(p.mean()), "prevalence": float(y.mean())}
        for k, (a_, b_) in CONTRASTS.items():
            ba, bb = np.array(bs[a_]), np.array(bs[b_])
            dd = ba - bb
            r["diff"][k] = {"auroc": float(A(y, Pm[a_][:, j]) - A(y, Pm[b_][:, j])), "auroc_ci": np.percentile(dd[:, 0], [2.5, 97.5]).tolist(),
                            "auprc": float(AP(y, Pm[a_][:, j]) - AP(y, Pm[b_][:, j])), "auprc_ci": np.percentile(dd[:, 1], [2.5, 97.5]).tolist(),
                            "share_auroc_gt0": float((dd[:, 0] > 0).mean())}
        r["valid_resamples"] = n_ok
        res[e] = r
        print(f"[{tag}] {e}: n={r['samples']} events={r['events']} | " + " | ".join(
            f"{k} dAUROC {r['diff'][k]['auroc']:+.3f} [{r['diff'][k]['auroc_ci'][0]:+.3f},{r['diff'][k]['auroc_ci'][1]:+.3f}]" for k in CONTRASTS),
            round(time.time() - t_start), "s", flush=True)
    return res


out["over80"] = evaluate(ext, P, idx, EPS, "over80")
json.dump(out, open(f"{ROOT}/results/rev/hallym_age81_W.json", "w"), indent=1)

# ---------- death-time uncertainty (logic of hallym_time_mi.py, adapted)
RAW = f"{ROOT}/data/hallym_raw"
coh = c81.set_index("stay_id").copy()
dd_ = {}
for s in coh["hospital"].unique():
    d = pd.read_csv(f"{RAW}/{s}/discharge.csv", low_memory=False, usecols=["hadm_id", "death_flag", "death_date"])
    d["stay_id"] = s + "_" + d["hadm_id"].astype(str)
    dd_.update(dict(zip(d["stay_id"], pd.to_datetime(d["death_date"], errors="coerce"))))
coh["death_date"] = coh.index.map(dd_)
dead = coh["t_death_h"].notna()
t_death = coh["t0"] + pd.to_timedelta(coh["t_death_h"], unit="h")
from_last = dead & (t_death.dt.normalize() >= coh["death_date"] - pd.Timedelta(days=1)) & (t_death.dt.normalize() <= coh["death_date"]) \
    & ~((t_death - t_death.dt.normalize()) == pd.Timedelta(hours=12))
day0 = coh["death_date"]
lo = pd.to_datetime(pd.Series(np.where(from_last, np.maximum(t_death, day0), day0), index=coh.index))
hi = day0 + pd.Timedelta(hours=24)
ok = dead & coh["death_date"].notna() & (hi > lo)
lo_h = ((lo - coh["t0"]).dt.total_seconds() / 3600)[ok]
hi_h = ((hi - coh["t0"]).dt.total_seconds() / 3600)[ok]
info = {"deaths": int(dead.sum()), "with_interval": int(ok.sum()), "from_last_vital": int((from_last & ok).sum()),
        "interval_hours_median": float((hi_h - lo_h).median()), "interval_hours_iqr": [float(x) for x in (hi_h - lo_h).quantile([.25, .75])]}
sid = ext["stay_id"].astype(str)
L = ext["landmark"].astype(float)
maxL = pd.Series(L).groupby(sid).max()
info["lower_bound_raised_to_last_landmark"] = int((lo_h < maxL.reindex(lo_h.index).fillna(-np.inf)).sum())
lo_h = np.maximum(lo_h, maxL.reindex(lo_h.index).fillna(-np.inf))
lo_s = lo_h.reindex(sid).values
hi_s = hi_h.reindex(sid).values
has = ~np.isnan(lo_s)
assert np.all(L[has] <= lo_s[has] + 1e-6), "a landmark lies after the earliest possible death time"
default_td = coh["t_death_h"].reindex(sid).values            # deaths without an interval keep their default time
HZ = {"y24": 24, "y48": 48}
rs2 = np.random.RandomState(0)
idx2 = list(boot_idx(subj, B, np.random.RandomState(1)))
tm = {"info": info}
for ep, w in HZ.items():
    j = EPS.index(ep)
    gains = {k: [] for k in CONTRASTS}
    mod = {g: [] for g in MODELS}
    npos = []
    for ii in idx2:
        u = pd.Series(rs2.rand(len(lo_h)), index=lo_h.index)
        td = (lo_h + u * (hi_h - lo_h)).reindex(sid).values
        td = np.where(has, td, default_td)
        y = np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int))
        npos.append(int(y.sum()))
        yb = y[ii]
        if not 0 < yb.sum() < len(yb):
            continue
        r = {g: (A(yb, P[g][ii, j]), AP(yb, P[g][ii, j])) for g in MODELS}
        for g in MODELS:
            mod[g].append(r[g])
        for k, (a_, b_) in CONTRASTS.items():
            gains[k].append([r[a_][0] - r[b_][0], r[a_][1] - r[b_][1]])
    t = {"events_default": int(ext[ep].sum()), "events_imputed_median": float(np.median(npos)), "events_imputed_range": [min(npos), max(npos)], "models": {}}
    for g in MODELS:
        v = np.array(mod[g])
        t["models"][g] = {"auroc": [float(np.median(v[:, 0])), *np.percentile(v[:, 0], [2.5, 97.5]).tolist()],
                          "auprc": [float(np.median(v[:, 1])), *np.percentile(v[:, 1], [2.5, 97.5]).tolist()]}
    for k, v in gains.items():
        v = np.array(v)
        t[k] = {"auroc": [float(np.median(v[:, 0])), *np.percentile(v[:, 0], [2.5, 97.5]).tolist()],
                "auprc": [float(np.median(v[:, 1])), *np.percentile(v[:, 1], [2.5, 97.5]).tolist()],
                "share_auroc_gt0": float((v[:, 0] > 0).mean())}
    tm[ep] = t
    print(f"[timemi {ep}] events default {t['events_default']} imputed {t['events_imputed_median']:.0f} | "
          + " | ".join(f"{k} {cnt(t[k]['auroc'])}" for k in CONTRASTS), round(time.time() - t_start), "s", flush=True)
out["timemi"] = tm

# ---------- pooled 18-100 view
Pp = {g: np.concatenate([O[g], P[g]]) for g in MODELS}
pooled = {k: np.concatenate([orig[k], ext[k]]) for k in ["stay_id", "subject_id", "landmark"] + EPS}
pooled["stay_id"] = pooled["stay_id"].astype(str)
rs3 = np.random.RandomState(2)
idx3 = list(boot_idx(pooled["subject_id"].astype(str), B, rs3))
out["pooled"] = evaluate(pooled, Pp, idx3, EPS, "pooled")
out["pooled_note"] = {"samples_18_80": int(len(orig["stay_id"])), "samples_over80": int(N),
                      "stays_in_both_cohorts": overlap["stays_in_both"], "patients_in_both": overlap["patients_in_both"],
                      "cache_check_max_abs_diff_W_base": float(chk)}
out["runtime_s"] = round(time.time() - t_start)
json.dump(out, open(f"{ROOT}/results/rev/hallym_age81_W.json", "w"), indent=1)

# ---------- markdown
def log_table(path):
    ls = [l.rstrip() for l in open(path) if l.strip()]
    i = [k for k, l in enumerate(ls) if l.lstrip().startswith("site")][0]
    return "\n".join(ls[i:i + 6])


def tbl(res, eps, diffs=True):
    s = ""
    for e in eps:
        r = res[e]
        s += f"\n**{e}**: {r['samples']} samples, {r['stays']} stays, {r['events']} event samples ({r['stays_with_event']} stays)\n\n"
        s += "| model | AUROC [95% CI] | AUPRC [95% CI] | O/E | cal. intercept | cal. slope |\n|---|---|---|---|---|---|\n"
        for g, m in r["models"].items():
            s += (f"| {g} ({MODELS[g]}) | {m['auroc']:.3f} [{m['auroc_ci'][0]:.3f}, {m['auroc_ci'][1]:.3f}] | "
                  f"{m['auprc']:.3f} [{m['auprc_ci'][0]:.3f}, {m['auprc_ci'][1]:.3f}] | {m['oe']:.2f} | {m['intercept']:+.2f} | {m['slope']:.2f} |\n")
        s += "\n| contrast | dAUROC [95% CI] | dAUPRC [95% CI] | P(dAUROC>0) |\n|---|---|---|---|\n"
        for k, d_ in r["diff"].items():
            s += (f"| {k} | {d_['auroc']:+.3f} [{d_['auroc_ci'][0]:+.3f}, {d_['auroc_ci'][1]:+.3f}] | "
                  f"{d_['auprc']:+.3f} [{d_['auprc_ci'][0]:+.3f}, {d_['auprc_ci'][1]:+.3f}] | {d_['share_auroc_gt0']:.3f} |\n")
    return s


md = f"""# Hallym patients older than 80: frozen-model evaluation (revision analysis)

Models, profiles and thresholds are unchanged (trained on MIMIC-IV, Hallym profiles from the 18-80 cohort); no retraining or
recalibration. Cohort rule identical to the main Hallym cohort except age > 80 (no upper limit); first eligible admission per
patient is applied within the over-80 stratum. Five-seed (s2-s6) mean ensembles. Patient-cluster bootstrap, B={B}.
Only aggregates are reported. Code: src/rev_extract_hallym_age.py, src/rev_hallym_age_eval.py.

## Cohort funnel (per hospital; counts of admissions)

Over-80 (AGE_MIN=81):
```
{log_table(f"{ROOT}/logs/rev_extract_age81.log")}
```
18-80 (paper cohort, reproduced with the same script; stay list and death times identical to data/hallym_cohort72.parquet):
```
{log_table(f"{ROOT}/logs/rev_extract_age18chk.log")}
```
Dynamic landmarks 12-72 h: over-80 {N} samples from {len(np.unique(ext['stay_id']))} stays (stays alive/monitored at hour 12: {desc['stays']}; the rest leave the ICU-level-care window before the first landmark).
Over-80 cohort: age median {desc['age_median']:.0f} (IQR {desc['age_iqr'][0]:.0f}-{desc['age_iqr'][1]:.0f}, max {desc['age_max']:.0f}); in-hospital deaths {desc['hosp_deaths']}.

Overlap: {overlap['patients_in_both']} of {overlap['over80_patients']} over-80 patients also appear in the 18-80 cohort (aged across the boundary between admissions);
{overlap['stays_in_both']} shared stays. Pooled bootstrap treats shared patients as one cluster.

## Over-80 cohort
{tbl(out['over80'], EPS)}
## Death-time uncertainty (uniform draw within the allowed interval, one draw per bootstrap resample)
Interval info: {json.dumps(info)}

| endpoint | contrast | dAUROC median [95% interval] | dAUPRC median [95% interval] | P(dAUROC>0) |
|---|---|---|---|---|
"""
for ep in HZ:
    for k in CONTRASTS:
        t = tm[ep][k]
        md += f"| {ep} (events default {tm[ep]['events_default']}, imputed median {tm[ep]['events_imputed_median']:.0f}) | {k} | {cnt(t['auroc'])} | {cnt(t['auprc'])} | {t['share_auroc_gt0']:.3f} |\n"
md += f"""
## Pooled 18-100 view (18-80 cohort {len(orig['stay_id'])} samples + over-80 {N} samples)
Ensemble predictions of the 18-80 cohort from results/hallym_W_preds.npz (W_rwH computed with frozen_preds; cache check W_base max abs diff {float(chk):.2e}).
{tbl(out['pooled'], EPS)}
Runtime {out['runtime_s']} s on {dev}.
"""
open(f"{ROOT}/paper/notes/rev_hallym_age81.md", "w").write(md)
print("done", out["runtime_s"], "s")
