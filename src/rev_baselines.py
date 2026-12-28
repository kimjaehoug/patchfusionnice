"""Revision analyses 1-2 (aggregates only; no per-row output).
 1. Label-efficient comparator at Hallym: logistic recalibration of the backbone (and of rate-level re-observation) with k labelled
    PATIENTS vs label-free re-observation, evaluated on the remaining patients (200 repetitions per k).
 2. Simple severity scores: NEWS2-like (restricted and, in eICU, full) from raw last-recorded values, and eICU APACHE IVa predicted
    hospital mortality, against the backbone / rate-level / three-scale / generic models.
Writes results/rev/baselines_W.json.   Usage: python rev_baselines.py [--part 1|2|both]
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from eval_hallym import boot_idx
from link_eval import low_tertile
from bootstrap_par import boot_metric, boot_diff

ROOT = T.ROOT
OUT = f"{ROOT}/results/rev"
os.makedirs(OUT, exist_ok=True)
S5 = (2, 3, 4, 5, 6)
EPS = ["y24", "y48", "y168", "yhosp"]
APACHE = os.environ.get("EICU_DIR", f"{ROOT}/data/raw/eicu-collaborative-research-database-2.0") + "/apachePatientResult.csv.gz"


# ---------------------------------------------------------------------------------------------------------- helpers
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_recal(y, lp, slope=True):
    """MLE of logit(p') = a + b*lp (b free) or a + lp (b = 1). Newton, damped; coefficients bounded to |.|<=10 (separation)."""
    if slope:
        X = np.c_[np.ones_like(lp), lp]
        b = np.array([0.0, 1.0])
        for _ in range(100):
            mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
            g = X.T @ (y - mu)
            H = (X * (mu * (1 - mu))[:, None]).T @ X + 1e-8 * np.eye(2)
            step = np.linalg.solve(H, g)
            b = np.clip(b + np.clip(step, -2, 2), -10, 10)
            if np.abs(step).max() < 1e-8:
                break
        return b[0], b[1]
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-np.clip(a + lp, -30, 30)))
        step = (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
        a = float(np.clip(a + np.clip(step, -2, 2), -10, 10))
        if abs(step) < 1e-9:
            break
    return a, 1.0


def calib(y, p):                                       # as clinical_utility.calib (intercept with offset, slope)
    lp = logit(p)
    b = np.zeros(2)
    X = np.c_[np.ones_like(lp), lp]
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - mu)
        H = (X * (mu * (1 - mu))[:, None]).T @ X
        b = b + np.linalg.solve(H + 1e-9 * np.eye(2), g)
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return {"intercept": a, "slope": b[1], "brier": float(np.mean((p - y) ** 2)), "oe": float(y.sum() / p.sum())}


def nb(y, p, pt):
    a = p >= pt
    return ((a & (y == 1)).sum() - (a & (y == 0)).sum() * pt / (1 - pt)) / len(y)


def metrics(y, p):
    c = calib(y, p)
    return {"oe": c["oe"], "cal_intercept": c["intercept"], "cal_slope": c["slope"], "brier": c["brier"],
            "auroc": A(y, p), "auprc": AP(y, p), "nb05": nb(y, p, 0.05), "nb10": nb(y, p, 0.10)}


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan] * 3


# ---------------------------------------------------------------------------------------------------------- task 1
def task1(h, P):
    out = {"settings": {"k": [10, 25, 50, 100, 200, 400], "reps": 200, "seed": "RandomState(k)", "recal": "logit(p')=a+b*logit(p) (unpenalised, |coef|<=10) and intercept-only (b=1)",
                        "evaluation": "all reassessments of the patients not sampled", "n_patients": int(len(np.unique(h['subject_id'])))}}
    subj = np.asarray(h["subject_id"]).astype(str)
    u, inv = np.unique(subj, return_inverse=True)
    NP = len(u)
    for ep, j in (("y24", 0), ("y48", 1)):
        y = h[ep].astype(float)
        R = {}
        lab_free = {"backbone": "W_base", "generic": "W_gen", "rate_level": "W_thinH", "three_scale": "W_propH"}
        recal_src = {"backbone": "W_base", "rate_level": "W_thinH"}
        LP = {g: logit(P[t][:, j]) for g, t in recal_src.items()}
        for k in out["settings"]["k"]:
            rs = np.random.RandomState(k)
            acc, skipped = {}, 0
            for rep in range(200):
                sel = rs.choice(NP, k, replace=False)
                is_tr = np.zeros(NP, bool)
                is_tr[sel] = True
                tr = is_tr[inv]
                te = ~tr
                ytr, yte = y[tr], y[te]
                if ytr.min() == ytr.max() or yte.min() == yte.max():
                    skipped += 1
                    continue
                res = {}
                for g, t in lab_free.items():
                    res[f"{g}:label_free"] = metrics(yte, P[t][te, j])
                for g in recal_src:
                    for nm, sl in (("recal_ab", True), ("recal_a", False)):
                        a, b = fit_recal(ytr, LP[g][tr], sl)
                        pr = 1 / (1 + np.exp(-(a + b * LP[g][te])))
                        res[f"{g}:{nm}"] = {**metrics(yte, pr), "a": a, "b": b}
                for key, mm in res.items():
                    for mn, v in mm.items():
                        acc.setdefault(key, {}).setdefault(mn, []).append(v)
            R[str(k)] = {"skipped": skipped, "used": 200 - skipped,
                         "models": {key: {mn: ci(v) for mn, v in d.items()} for key, d in acc.items()}}
            m = R[str(k)]["models"]
            print(f"[T1 {ep} k={k}] used {200 - skipped}  "
                  f"OE bb-recal_ab {m['backbone:recal_ab']['oe'][0]:.2f} bb-recal_a {m['backbone:recal_a']['oe'][0]:.2f} thin-recal_a {m['rate_level:recal_a']['oe'][0]:.2f} | "
                  f"label-free thin {m['rate_level:label_free']['oe'][0]:.2f} three {m['three_scale:label_free']['oe'][0]:.2f} | "
                  f"AUPRC bb {m['backbone:recal_ab']['auprc'][0]:.3f} thin {m['rate_level:label_free']['auprc'][0]:.3f} three {m['three_scale:label_free']['auprc'][0]:.3f}", flush=True)
        # full-sample reference: label-free models on all rows (not a held-out set)
        R["all_rows_label_free"] = {g: metrics(y, P[t][:, j]) for g, t in lab_free.items()}
        out[ep] = R
    return out


# ---------------------------------------------------------------------------------------------------------- task 2
def last_val(x, m, c, win):
    """last truly recorded value (m>0) of channel c in the last `win` hours of the 48-h window; NaN if none."""
    mm = m[:, -win:, c] > 0
    any_ = mm.any(1)
    pos = win - 1 - np.argmax(mm[:, ::-1], 1)
    v = x[np.arange(len(x)), 48 - win + pos, c].astype(float)
    return np.where(any_, v, np.nan)


def pts(v, bins):
    """bins: list of (lo, hi, points) with lo<=v<hi (hi exclusive); NaN -> 0."""
    s = np.zeros(len(v))
    for lo, hi, p in bins:
        s = np.where((v >= lo) & (v < hi), p, s)
    return s


def news2(x, m, win, full):
    rr, tp, hr, sp, sb = [last_val(x, m, c, win) for c in (0, 1, 2, 3, 4)]
    inf = np.inf
    s = (pts(rr, [(-inf, 8.5, 3), (8.5, 11.5, 1), (11.5, 20.5, 0), (20.5, 24.5, 2), (24.5, inf, 3)])
         + pts(sp, [(-inf, 91.5, 3), (91.5, 93.5, 2), (93.5, 95.5, 1), (95.5, inf, 0)])
         + pts(sb, [(-inf, 90.5, 3), (90.5, 100.5, 2), (100.5, 110.5, 1), (110.5, 219.5, 0), (219.5, inf, 3)])
         + pts(hr, [(-inf, 40.5, 3), (40.5, 50.5, 1), (50.5, 90.5, 0), (90.5, 110.5, 1), (110.5, 130.5, 2), (130.5, inf, 3)])
         + pts(tp, [(-inf, 35.05, 3), (35.05, 36.05, 1), (36.05, 38.05, 0), (38.05, 39.05, 1), (39.05, inf, 2)]))
    comp = {"rr": float(np.isnan(rr).mean()), "spo2": float(np.isnan(sp).mean()), "sbp": float(np.isnan(sb).mean()),
            "hr": float(np.isnan(hr).mean()), "temp": float(np.isnan(tp).mean())}
    if full:
        gcs, fio2, vent = [last_val(x, m, c, win) for c in (21, 18, 19)]
        f = np.where(np.nanmax(fio2) <= 1.5, fio2 * 100, fio2)
        o2 = ((f > 21.5) | (vent > 0.5))
        s = s + 3 * (gcs < 15) + 2 * o2          # NaN comparisons are False -> 0
        comp.update({"gcs": float(np.isnan(gcs).mean()), "fio2": float(np.isnan(fio2).mean()), "vent": float(np.isnan(vent).mean())})
    return s, comp


def boot_table(y_all, scores, cl, ep_list, B=1000, pairs=()):
    """scores: dict name -> dict ep -> array. Returns {ep: {name: {auroc:[pt,lo,hi], auprc:[...]}, 'diff': ...}}"""
    idx0 = list(boot_idx(cl, B, np.random.RandomState(0)))
    res = {}
    for ep in ep_list:
        y = y_all[ep]
        ii = [i for i in idx0 if 0 < y[i].sum() < len(i)]
        r, bs = {}, {}
        for nm, sc in scores.items():
            s = sc[ep]
            bs[nm] = {"auroc": boot_metric(A, y, s, ii), "auprc": boot_metric(AP, y, s, ii)}
            r[nm] = {"auroc": [A(y, s), *np.percentile(bs[nm]["auroc"], [2.5, 97.5]).tolist()],
                     "auprc": [AP(y, s), *np.percentile(bs[nm]["auprc"], [2.5, 97.5]).tolist()]}
        for a_, b_ in pairs:
            if a_ in scores and b_ in scores:
                r[f"{a_}-{b_}"] = {mn: [r[a_][mn][0] - r[b_][mn][0], *np.percentile(bs[a_][mn] - bs[b_][mn], [2.5, 97.5]).tolist()] for mn in ("auroc", "auprc")}
        r["_n"] = int(len(y)); r["_events"] = int(y.sum()); r["_resamples_used"] = len(ii)
        res[ep] = r
        print(f"  {ep}: " + "  ".join(f"{n} {r[n]['auroc'][0]:.3f}/{r[n]['auprc'][0]:.3f}" for n in scores), flush=True)
    return res


def task2(h, e, P, low):
    out = {}
    EP3 = ["y24", "y48", "yhosp"]
    PAIRS = (("three_scale", "news2_restricted_12h"), ("three_scale", "news2_restricted_48h"), ("backbone", "news2_restricted_12h"),
             ("three_scale", "news2_full_12h"), ("three_scale", "news2_full_48h"))
    # ---- Hallym
    sc = {}
    for nm, t in (("backbone", "W_base"), ("rate_level", "W_thinH"), ("three_scale", "W_propH"), ("generic", "W_gen")):
        sc[nm] = {ep: P[t][:, j] for j, ep in enumerate(EPS) if ep in EP3}
    comp = {}
    for win in (12, 48):
        s, cmp_ = news2(h["x"], h["m"], win, False)
        sc[f"news2_restricted_{win}h"] = {ep: s for ep in EP3}
        comp[f"restricted_{win}h"] = {"missing_fraction": cmp_, "score_mean": float(s.mean()), "score_max": float(s.max())}
    print("[T2 Hallym]", flush=True)
    out["hallym"] = {"components": comp, "results": boot_table({ep: h[ep] for ep in EP3}, sc, h["subject_id"], EP3, pairs=PAIRS)}
    # ---- eICU low-testing
    sc, comp = {}, {}
    for nm, t in (("backbone", "W_base"), ("rate_level", "W_thinE"), ("three_scale", "W_propE"), ("generic", "W_gen")):
        ext = np.mean([np.load(f"{ROOT}/results/preds/{t}_s{s}.npz")["ext"] for s in S5], 0)
        sc[nm] = {ep: ext[:, j] for j, ep in enumerate(EPS) if ep in EP3}
    NEWS_ALL = {}
    for win in (12, 48):
        for full in (False, True):
            s, cmp_ = news2(e["x"], e["m"], win, full)
            key = f"news2_{'full' if full else 'restricted'}_{win}h"
            NEWS_ALL[key] = s
            comp[key] = {"missing_fraction_low": cmp_, "score_mean_low": float(s[low].mean()), "score_max": float(s.max())}
    for k, s in NEWS_ALL.items():
        sc[k] = {ep: s for ep in EP3}
    sub = lambda d, m: {n: {ep: v[m] for ep, v in dd.items()} for n, dd in d.items()}
    print("[T2 eICU low]", flush=True)
    out["eicu_low"] = {"components": comp, "results": boot_table({ep: e[ep][low] for ep in EP3}, sub(sc, low), e["site"][low], EP3, pairs=PAIRS)}
    # ---- APACHE IVa (first-24-h score, not a landmark model)
    ap = pd.read_csv(APACHE, usecols=["patientunitstayid", "apacheversion", "predictedhospitalmortality"], low_memory=False)
    ap = ap[ap["apacheversion"].astype(str).str.strip() == "IVa"].copy()
    ap["pred"] = pd.to_numeric(ap["predictedhospitalmortality"], errors="coerce")
    ap = ap[ap["pred"] >= 0].drop_duplicates("patientunitstayid").set_index("patientunitstayid")["pred"]
    sid = pd.to_numeric(pd.Series(np.asarray(e["stay_id"])), errors="coerce").values
    apv = pd.Series(sid).map(ap).values.astype(float)
    have = ~np.isnan(apv)
    out["apache"] = {"note": "APACHE IVa uses first-24-h data; not a landmark model. Rows = landmark reassessments (12-72 h) with a valid IVa prediction.",
                     "stays_with_score": int(len(ap)), "rows_with_score_all": int(have.sum()), "rows_with_score_low": int((have & low).sum()),
                     "rows_total_all": int(len(have)), "rows_total_low": int(low.sum()),
                     "stays_with_score_in_analysis": int(len(np.unique(sid[have]))), "stays_in_analysis": int(len(np.unique(sid)))}
    full_sc = {nm: {ep: v[ep] for ep in EP3} for nm, v in sc.items() if not nm.startswith("news2")}
    ext_all = {}
    for nm, t in (("backbone", "W_base"), ("rate_level", "W_thinE"), ("three_scale", "W_propE"), ("generic", "W_gen")):
        ext_all[nm] = np.mean([np.load(f"{ROOT}/results/preds/{t}_s{s}.npz")["ext"] for s in S5], 0)
    for label, msk in (("low_testing", have & low), ("all_hospitals", have)):
        s_ = {nm: {ep: ext_all[nm][msk][:, j] for j, ep in enumerate(EPS) if ep in EP3} for nm in ext_all}
        s_["apache_iva"] = {ep: apv[msk] for ep in EP3}
        for k in ("news2_restricted_12h", "news2_full_12h"):
            s_[k] = {ep: NEWS_ALL[k][msk] for ep in EP3}
        print(f"[T2 APACHE {label}] rows {int(msk.sum())}", flush=True)
        out["apache"][label] = boot_table({ep: e[ep][msk] for ep in EP3}, s_, e["site"][msk], ["yhosp", "y24"],
                                          pairs=(("three_scale", "apache_iva"), ("backbone", "apache_iva"), ("rate_level", "apache_iva")))
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--part", default="both")
    a = ap_.parse_args()
    t0 = time.time()
    res_path = f"{OUT}/baselines_W.json"
    out = json.load(open(res_path)) if os.path.exists(res_path) else {}
    h = T.load("hallym_dyn")
    P = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
    print(f"loaded Hallym {len(h['y24'])} rows, {len(np.unique(h['subject_id']))} patients, {time.time() - t0:.0f}s", flush=True)
    if a.part in ("1", "both"):
        out["task1_label_efficiency"] = task1(h, P)
        json.dump(out, open(res_path, "w"), indent=1, default=float)
    if a.part in ("2", "both"):
        e = T.load("eicu_dyn")
        low = low_tertile(e)
        print(f"loaded eICU {len(e['y24'])} rows, low {int(low.sum())}, {time.time() - t0:.0f}s", flush=True)
        # quick aggregate sanity of the channels used (no row-level output)
        for c, nm in ((18, "fio2"), (19, "vent"), (21, "gcs")):
            v = e["x"][:, :, c][e["m"][:, :, c] > 0]
            print(f"  eICU {nm}: recorded fraction {float((e['m'][:, :, c] > 0).mean()):.3f}, q05/50/95 {np.percentile(v, [5, 50, 95]).round(2).tolist()}", flush=True)
        out["task2_severity_scores"] = task2(h, e, P, low)
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(res_path, "w"), indent=1, default=float)
    print(f"written {res_path}, runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
