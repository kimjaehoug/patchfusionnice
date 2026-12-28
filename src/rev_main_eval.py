"""Revision analysis for the main full-data comparison (frozen five-seed models; no retraining, no recalibration).

Targets: Hallym (patient-cluster bootstrap, B = 2000) and low-testing eICU-CRD (hospital-cluster bootstrap, B = 1000).
Models: backbone W_base, generic W_gen, reweighting W_rw*, selection-only W_sel*, domain-adversarial WF_dan* (full-data DANN),
rate-level re-observation W_thin* ("rate"), three-scale re-observation W_prop* ("three"); suffix H / E = profile from Hallym / eICU-CRD
targets. Cross-target comparators: rate_E, three_E at Hallym; rate_H, three_H at eICU-CRD. Only aggregate statistics are written.

Task 1  Hallym per-seed predictions (cached in results/rev/hallym_seed_preds.npz) and sanity check against hallym_W_preds.npz.
Task 2  Hallym metrics (AUROC, AUPRC, O/E, calibration-in-the-large intercept, calibration slope, Brier; y24, y48, y168, yhosp) in four modes
          a  default labels, five-seed ensemble fixed            (uncertainty: patient resampling)
          b  default labels, seed-inclusive                      (+ each model draws 5 seed indices with replacement, averages those seeds)
          c  death-time draws, ensemble fixed                    (+ one uniform death time per in-hospital death, shared by all models)
          d  death-time draws, seed-inclusive
        Point estimate: a, b = full data with the 5-seed ensemble; c, d = median over resamples of the full-data metric under a draw.
        Resamples whose labels are single-class (per horizon) are skipped and counted. Death-time draw: hallym_time_mi.py construction.
        Fixed threshold (deployable): per model t = quantile(development OOF y24 predictions, 1 - 0.10); alert rate, landmark sensitivity
        and PPV for y24 (threshold kept fixed also in seed-inclusive modes).
Task 3  Stay-level detection for y24 at the deployable q = 0.10 threshold.
          positive stay      >= 1 landmark with y24 = 1;
          detected (NEW)     >= 1 alert at a landmark with y24 = 1 (alert followed by death within 24 h); lead = death time - landmark time
                             of the first such alert;
          early warning (OLD, clinical_utility.stay_level) alert at or before the first positive landmark; lead = death time - first alert;
          workload           share of surviving stays (yhosp == 0 at all landmarks) with >= 1 alert; alerts per 100 reassessments; alerts per
                             patient-day (patient-days = reassessments * 12 h / 24 h); alert episodes (consecutive alerting landmarks of a
                             stay count once) per 100 patient-days.
        Hallym: default labels and death-time draws; eICU-CRD low-testing: default labels. Weighted stay-level bootstrap = cluster resample.
Task 4  Net benefit of y24 alerts over 49 thresholds 0.01..0.25 (step 0.005); for rate and three, per named comparator the number of
        thresholds with larger point NB and with a 95% CI of the difference excluding zero.
Task 5  Cross-target matrix (own-target vs cross-target profile) at Hallym (default labels, death-time draws) and low-testing eICU-CRD.
Seeds: boot Hallym RandomState(101), death-time draws RandomState(102), seed draws RandomState(103), eICU boot RandomState(201).
Writes results/rev/main_W.json and paper/notes/rev_main_results.md."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import json
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from eval_hallym import frozen_preds, boot_idx
from link_eval import low_tertile

ROOT = T.ROOT
REV = f"{ROOT}/results/rev"
SEEDS = (2, 3, 4, 5, 6)
EPS = ["y24", "y48", "y168", "yhosp"]
MET = ["auroc", "auprc", "oe", "intercept", "slope", "brier"]
THR = ["alert_rate", "sensitivity", "ppv"]
Q = 0.10
NPROC = int(os.environ.get("REV_NPROC", 32))
B_H, B_E = 2000, 1000
NBT = np.round(np.arange(0.01, 0.2501, 0.005), 3)          # 49 thresholds
NB_REP = (0.05, 0.10, 0.15, 0.20)
T0 = time.time()
torch.set_num_threads(16)

TAGS_H = {"backbone": "W_base", "generic": "W_gen", "reweight": "W_rwH", "selection": "WF_NONE", "dann": "WF_danH",
          "rate": "W_thinH", "three": "W_propH", "rate_E": "W_thinE", "three_E": "W_propE"}
TAGS_H["selection"] = "W_selH"
TAGS_E = {"backbone": "W_base", "generic": "W_gen", "reweight": "W_rwE", "selection": "W_selE", "dann": "WF_danE",
          "rate": "W_thinE", "three": "W_propE", "rate_H": "W_thinH", "three_H": "W_propH"}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- parallel helper
_G = {}


def _run_chunk(args):
    lo, hi = args
    return [_G["fn"](b) for b in range(lo, hi)]


def pmap(fn, B):
    """Evaluate fn(b), b = 0..B-1, in forked workers (arrays shared copy-on-write); returns list in order."""
    edges = np.linspace(0, B, NPROC * 3 + 1).astype(int)
    jobs = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    _G["fn"] = fn                                               # closures are inherited through fork, not pickled
    with ProcessPoolExecutor(NPROC, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_run_chunk, jobs))
    _G.clear()
    return [r for p in parts for r in p]


# ----------------------------------------------------------------------------------------------- metrics
def calib(y, p):
    """Same estimator as clinical_utility.calib (Newton, early stop on convergence)."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    b = np.zeros(2)
    X = np.c_[np.ones_like(lp), lp]
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - mu); H = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.clip(np.linalg.solve(H + 1e-9 * np.eye(2), g), -5, 5)   # clip only guards against divergence
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = float(np.clip((y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9), -5, 5))
        a += step
        if abs(step) < 1e-9:
            break
    return a, b[1]


def metrics(y, p, full=True):
    out = [A(y, p), AP(y, p), y.sum() / p.sum()]
    if full:
        a, s = calib(y.astype(float), p)
        out += [a, s, np.mean((p - y) ** 2)]
    return out


def ev(Y, P, idx, thr, full=True):
    """Y: (4, n) labels; P: (M, n, 4) predictions; idx: resample indices or None; thr: (M,) y24 thresholds or None.
    Returns (M, 4, 6 or 3) metrics (nan where labels are single-class) and (M, 3) fixed-threshold stats for y24."""
    M = P.shape[0]
    out = np.full((M, 4, 6 if full else 3), np.nan)
    th = np.full((M, 3), np.nan)
    for j in range(4):
        y = Y[j] if idx is None else Y[j][idx]
        if y.min() == y.max():
            continue
        for m in range(M):
            p = P[m, :, j] if idx is None else P[m, idx, j]
            out[m, j] = metrics(y, p, full)
            if j == 0 and thr is not None:
                a = p >= thr[m]
                tp = (a & (y == 1)).sum()
                th[m] = [a.mean(), tp / y.sum(), tp / max(a.sum(), 1)]
    return out, th


def pct(x, axis=0):
    return np.nanpercentile(x, [2.5, 97.5], axis=axis)


def fmt(v, lo=None, hi=None, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    s = f"{v:.{d}f}"
    return s if lo is None else f"{s} [{lo:.{d}f}, {hi:.{d}f}]"


# ----------------------------------------------------------------------------------------------- data
def oof_threshold(tag, q=Q):
    oof = np.nanmean([np.load(f"{ROOT}/results/preds/{tag}_s{s}.npz")["oof"] for s in SEEDS], 0)[:, 0]
    return float(np.quantile(oof[~np.isnan(oof)], 1 - q))


def hallym_seed_preds(h):
    cache = f"{REV}/hallym_seed_preds.npz"
    HS = dict(np.load(cache)) if os.path.exists(cache) else {}
    st = None
    for tag in dict.fromkeys(TAGS_H.values()):
        if tag in HS:
            continue
        if st is None:                                                      # full-MIMIC standardisation (slow load; only if needed)
            d = T.load("mimic_dyn"); st = T.fit_stats(d["x"]); del d
        HS[tag] = np.stack([frozen_preds(f"{tag}_s{s}", h, st, "cpu") for s in SEEDS]).astype(np.float32)   # CPU: GPUs are busy
        log("frozen preds", tag, HS[tag].shape)
        np.savez(cache, **HS)
    return HS


def death_time_construction(h):
    """Copy of hallym_time_mi.py: per in-hospital death the interval [lo, hi] (hours from t0) allowed by the records."""
    RAW = f"{ROOT}/data/hallym_raw"
    coh = pd.read_parquet(f"{ROOT}/data/hallym_cohort72.parquet").set_index("stay_id")
    dd = {}
    for s in coh["hospital"].unique():
        d = pd.read_csv(f"{RAW}/{s}/discharge.csv", low_memory=False, usecols=["hadm_id", "death_flag", "death_date"])
        d["stay_id"] = s + "_" + d["hadm_id"].astype(str)
        dd.update(dict(zip(d["stay_id"], pd.to_datetime(d["death_date"], errors="coerce"))))
    coh["death_date"] = coh.index.map(dd)
    dead = coh["t_death_h"].notna()
    t_death = coh["t0"] + pd.to_timedelta(coh["t_death_h"], unit="h")
    from_last = dead & (t_death.dt.normalize() >= coh["death_date"] - pd.Timedelta(days=1)) & (t_death.dt.normalize() <= coh["death_date"]) \
        & ~((t_death - t_death.dt.normalize()) == pd.Timedelta(hours=12))
    day0 = coh["death_date"]
    lo = np.where(from_last, np.maximum(t_death, day0), day0)
    lo = pd.to_datetime(pd.Series(lo, index=coh.index))
    hi = day0 + pd.Timedelta(hours=24)
    ok = dead & coh["death_date"].notna() & (hi > lo)
    lo_h = ((lo - coh["t0"]).dt.total_seconds() / 3600)[ok]
    hi_h = ((hi - coh["t0"]).dt.total_seconds() / 3600)[ok]
    sid = h["stay_id"].astype(str); L = h["landmark"].astype(float)
    maxL = pd.Series(L).groupby(sid).max()
    raised = lo_h < maxL.reindex(lo_h.index).fillna(-np.inf)
    lo_h = np.maximum(lo_h, maxL.reindex(lo_h.index).fillna(-np.inf))
    info = {"deaths": int(dead.sum()), "with_interval": int(ok.sum()), "lower_bound_raised_to_last_landmark": int(raised.sum()),
            "interval_hours_median": float((hi_h - lo_h).median())}
    return lo_h, hi_h, info


# ----------------------------------------------------------------------------------------------- stay-level
STAT = ["positives", "detected_new", "sens_new", "lead_new_median_h", "detected_old", "sens_old", "lead_old_median_h",
        "survivors", "surv_alert_share", "alerts_per100_reassess", "alerts_per_patient_day", "episodes_per100_patient_days"]


class StayCtx:
    """Stay structure of a (sub)sample: samples sorted by (stay, landmark)."""

    def __init__(self, sid, L, yhosp):
        o = np.lexsort((L, sid))
        s = sid[o]
        ch = np.r_[True, s[1:] != s[:-1]]
        self.o, self.st, self.seg = o, np.where(ch)[0], np.cumsum(ch) - 1
        self.L = L[o].astype(float)
        self.nl = np.diff(np.r_[self.st, len(o)])
        self.first = o[self.st]                              # original index of each stay's first sample
        yh = yhosp[o]
        self.surv = np.maximum.reduceat(yh, self.st) == 0
        self.consistent = bool((np.maximum.reduceat(yh, self.st) == np.minimum.reduceat(yh, self.st)).all())

    def per_stay(self, a, y, td):
        """a, y, td in ORIGINAL sample order. Returns per-stay quantities."""
        o, st, seg, Ls = self.o, self.st, self.seg, self.L
        a, y, td = a[o], y[o].astype(bool), td[o]
        hit = a & y
        pos = np.add.reduceat(y.astype(int), st) > 0
        det_new = np.add.reduceat(hit.astype(int), st) > 0
        fh = np.minimum.reduceat(np.where(hit, Ls, np.inf), st)
        tdh = np.minimum.reduceat(np.where(hit, td, np.inf), st)
        lead_new = np.where(det_new, tdh - fh, np.nan)
        fp = np.minimum.reduceat(np.where(y, Ls, np.inf), st)
        tdp = np.minimum.reduceat(np.where(y, td, np.inf), st)
        a1 = np.minimum.reduceat(np.where(a & (Ls <= fp[seg]), Ls, np.inf), st)
        det_old = np.isfinite(a1) & pos
        lead_old = np.where(det_old, tdp - a1, np.nan)
        prev = np.r_[False, a[:-1]]
        prev[st] = False
        return {"pos": pos, "det_new": det_new, "lead_new": lead_new, "det_old": det_old, "lead_old": lead_old,
                "n_alert": np.add.reduceat(a.astype(int), st), "ep": np.add.reduceat((a & ~prev).astype(int), st)}

    def stats(self, S, w):
        """w: weight (multiplicity) per stay."""
        pos, dn, do = (w * S["pos"]).sum(), (w * S["det_new"]).sum(), (w * S["det_old"]).sum()
        ln, lo = S["lead_new"], S["lead_old"]
        wi = w.astype(int)
        mn = np.median(np.repeat(ln[S["det_new"]], wi[S["det_new"]])) if dn > 0 else np.nan
        mo = np.median(np.repeat(lo[S["det_old"]], wi[S["det_old"]])) if do > 0 else np.nan
        sv = (w * self.surv).sum()
        sa = (w * self.surv * (S["n_alert"] > 0)).sum() / sv if sv > 0 else np.nan
        lm = (w * self.nl).sum()
        pd_ = lm * 12 / 24
        return [pos, dn, dn / pos if pos > 0 else np.nan, mn, do, do / pos if pos > 0 else np.nan, mo, sv, sa,
                100 * (w * S["n_alert"]).sum() / lm, (w * S["n_alert"]).sum() / pd_, 100 * (w * S["ep"]).sum() / pd_]


# ----------------------------------------------------------------------------------------------- Hallym main (tasks 1,2)
def hallym_part(h, HS, lo_h, hi_h, dinfo):
    n = len(h["y24"])
    names = list(TAGS_H)
    M = len(names)
    L = h["landmark"].astype(float); sid = h["stay_id"].astype(str)
    pos_ok = pd.Index(lo_h.index).get_indexer(sid)
    lo_a, hi_a = lo_h.values, hi_h.values
    td_def = np.where(h["yhosp"] == 1, L + h["t_event"], np.nan)
    HZ = {"y24": 24, "y48": 48, "y168": 168}

    def labels(td):
        return np.stack([np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int)) for w in HZ.values()] + [h["yhosp"].astype(int)])

    Y0 = np.stack([h[e].astype(int) for e in EPS])
    chk = (labels(td_def) != Y0).sum(1)
    log("default-label reconstruction mismatches (y24,y48,y168,yhosp):", chk.tolist())
    # dead stays lacking an interval keep their default death time (none expected)
    miss = (h["yhosp"] == 1) & (pos_ok < 0)
    dinfo["samples_of_dead_stays_without_interval"] = int(miss.sum())
    B = B_H
    U = np.random.RandomState(102).rand(B, len(lo_a))
    SP = np.random.RandomState(103).randint(0, len(SEEDS), (B, M, len(SEEDS)))

    def draw_td(b):
        td = np.where(pos_ok >= 0, lo_a[np.maximum(pos_ok, 0)] + U[b][np.maximum(pos_ok, 0)] * (hi_a - lo_a)[np.maximum(pos_ok, 0)], np.nan)
        return np.where(miss, td_def, td)

    P_ens = np.stack([HS[TAGS_H[k]].mean(0) for k in names])                      # (M, n, 4)
    P_seed = np.stack([HS[TAGS_H[k]] for k in names])                             # (M, 5, n, 4)
    thr = np.array([oof_threshold(TAGS_H[k]) for k in names])
    idxs = list(boot_idx(h["subject_id"], B, np.random.RandomState(101)))

    def seedmix(b):
        return np.stack([P_seed[m, SP[b, m]].mean(0) for m in range(M)])

    def work(b):
        ii = idxs[b]
        Yd = labels(draw_td(b))
        Ps = seedmix(b)
        r = {"a": ev(Y0, P_ens, ii, thr), "b": ev(Y0, Ps, ii, thr), "c": ev(Yd, P_ens, ii, thr), "d": ev(Yd, Ps, ii, thr),
             "cp": ev(Yd, P_ens, None, thr), "dp": ev(Yd, Ps, None, thr), "ev": Yd.sum(1)}
        return r

    log("Hallym task 2: resamples", B)
    R = pmap(work, B)
    pt_a = ev(Y0, P_ens, None, thr)
    res = {"models": {k: TAGS_H[k] for k in names}, "death_time": dinfo, "thresholds_t10": dict(zip(names, thr.tolist())),
           "default_label_reconstruction_mismatches": chk.tolist(), "modes": {}}
    arr = {m: np.stack([r[m][0] for r in R]) for m in "abcd"}                     # (B, M, 4, 6)
    thr_arr = {m: np.stack([r[m][1] for r in R]) for m in "abcd"}
    pnt = {"a": pt_a[0], "b": pt_a[0]}
    pnt_t = {"a": pt_a[1], "b": pt_a[1]}
    medp, medp_t = {}, {}
    for m, k in (("c", "cp"), ("d", "dp")):
        medp[m] = np.stack([r[k][0] for r in R])                                  # (B, M, 4, 6) full-data under draw
        medp_t[m] = np.stack([r[k][1] for r in R])
        pnt[m], pnt_t[m] = np.nanmedian(medp[m], 0), np.nanmedian(medp_t[m], 0)
    ev_med = np.median(np.stack([r["ev"] for r in R]), 0)
    PAIRS = [("rate", "backbone"), ("three", "backbone"), ("rate", "generic"), ("three", "generic"), ("three", "rate")]
    PAIRS += [(f, c) for f in ("rate", "three") for c in ("reweight", "selection", "dann")]
    PAIRS += [("rate_E", "backbone"), ("three_E", "backbone"), ("generic", "backbone"), ("rate", "rate_E"), ("three", "three_E")]
    ix = {k: i for i, k in enumerate(names)}
    for m in "abcd":
        mode = {"skipped_resamples": {e: int(np.isnan(arr[m][:, 0, j, 0]).sum()) for j, e in enumerate(EPS)},
                "events_default": Y0.sum(1).tolist(), "events_median_under_draws": ev_med.tolist() if m in "cd" else None,
                "models": {}, "diffs": {}, "thr_models": {}, "thr_diffs": {}}
        lo, hi = pct(arr[m]); tlo, thi = pct(thr_arr[m])
        for k in names:
            i = ix[k]
            mode["models"][k] = {e: {mt: [float(pnt[m][i, j, q]), float(lo[i, j, q]), float(hi[i, j, q])] for q, mt in enumerate(MET)}
                                 for j, e in enumerate(EPS)}
            mode["thr_models"][k] = {t: [float(pnt_t[m][i, q]), float(tlo[i, q]), float(thi[i, q])] for q, t in enumerate(THR)}
        for f, c in PAIRS:
            i, j_ = ix[f], ix[c]
            d = arr[m][:, i] - arr[m][:, j_]
            dl, dh = pct(d)
            dp = pnt[m][i] - pnt[m][j_] if m in "ab" else np.nanmedian(medp[m][:, i] - medp[m][:, j_], 0)
            mode["diffs"][f"{f}-{c}"] = {e: {mt: [float(dp[jj, q]), float(dl[jj, q]), float(dh[jj, q])] for q, mt in enumerate(MET)}
                                           for jj, e in enumerate(EPS)}
            dt = thr_arr[m][:, i] - thr_arr[m][:, j_]
            tl, th_ = pct(dt)
            tp = pnt_t[m][i] - pnt_t[m][j_] if m in "ab" else np.nanmedian(medp_t[m][:, i] - medp_t[m][:, j_], 0)
            mode["thr_diffs"][f"{f}-{c}"] = {t: [float(tp[q]), float(tl[q]), float(th_[q])] for q, t in enumerate(THR)}
        res["modes"][m] = mode
    log("Hallym task 2 done")
    return res, draw_td, P_ens, thr, idxs, labels


# ----------------------------------------------------------------------------------------------- stay-level (task 3)
def stay_part(ds, mask, cluster, P, thr, B, seed, draw_td, tags, y24_of, label="", draws=False):
    """ds fields restricted by mask; P: (M, n, 4) preds on masked samples; returns stay-level table."""
    names = list(tags)
    ix = {k: i for i, k in enumerate(names)}
    sid = ds["stay_id"][mask].astype(str); L = ds["landmark"][mask].astype(float); te = ds["t_event"][mask].astype(float)
    ctx = StayCtx(sid, L, ds["yhosp"][mask].astype(int))
    y_def = ds["y24"][mask].astype(int)
    td_def = L + te
    idxs = list(boot_idx(cluster, B, np.random.RandomState(seed)))
    A_ = {k: P[ix[k], :, 0] >= thr[ix[k]] for k in names}
    n = len(y_def)

    def one(b):
        w = np.bincount(idxs[b], minlength=n)[ctx.first].astype(float)
        if draws:
            td = draw_td(b); y = y24_of(td)
        else:
            td, y = td_def, y_def
        out = np.array([ctx.stats(ctx.per_stay(A_[k], y, td), w) for k in names])
        full = np.array([ctx.stats(ctx.per_stay(A_[k], y, td), np.ones(len(ctx.st))) for k in names]) if draws else None
        return out, full

    R = pmap(one, B)
    arr = np.stack([r[0] for r in R])                                           # (B, M, S)
    if draws:
        pt = np.nanmedian(np.stack([r[1] for r in R]), 0)
        ptd = np.stack([r[1] for r in R])
    else:
        pt = np.array([ctx.stats(ctx.per_stay(A_[k], y_def, td_def), np.ones(len(ctx.st))) for k in names])
    lo, hi = pct(arr)
    res = {"stays": int(len(ctx.st)), "survivor_stays": int(ctx.surv.sum()), "event_coding_consistent_within_stay": ctx.consistent,
           "models": {k: {s: [float(pt[ix[k], q]), float(lo[ix[k], q]), float(hi[ix[k], q])] for q, s in enumerate(STAT)} for k in names},
           "diffs": {}}
    for k in names:
        if k == "backbone":
            continue
        d = arr[:, ix[k]] - arr[:, ix["backbone"]]
        dl, dh = pct(d)
        dp = pt[ix[k]] - pt[ix["backbone"]] if not draws else np.nanmedian(ptd[:, ix[k]] - ptd[:, ix["backbone"]], 0)
        res["diffs"][f"{k}-backbone"] = {s: [float(dp[q]), float(dl[q]), float(dh[q])] for q, s in enumerate(STAT)}
    for f in ("rate", "three"):
        for c in ("generic", "reweight"):
            if f in ix and c in ix:
                d = arr[:, ix[f]] - arr[:, ix[c]]
                dl, dh = pct(d)
                dp = pt[ix[f]] - pt[ix[c]] if not draws else np.nanmedian(ptd[:, ix[f]] - ptd[:, ix[c]], 0)
                res["diffs"][f"{f}-{c}"] = {s: [float(dp[q]), float(dl[q]), float(dh[q])] for q, s in enumerate(STAT)}
    log("stay-level done", label)
    return res


# ----------------------------------------------------------------------------------------------- net benefit (task 4)
def nb_part(Y24, P, names, idxs, cluster_n, B, draw_labels=None, label=""):
    """Y24 default labels (n,), P (M, n) y24 predictions; NB at NBT thresholds, rows = models + treat_all."""
    n = len(Y24)
    Am = np.stack([(P[m][:, None] >= NBT[None, :]) for m in range(len(names))]).astype(np.float64)   # (M, n, T)
    odds = NBT / (1 - NBT)

    def nb_w(y, w):
        yw, nw = y * w, (1 - y) * w
        N = w.sum()
        tp = np.einsum("i,mit->mt", yw, Am); fp = np.einsum("i,mit->mt", nw, Am)
        nbm = (tp - fp * odds) / N
        prev = yw.sum() / N
        return np.vstack([nbm, (prev - (1 - prev) * odds)[None]])

    def one(b):
        w = np.bincount(idxs[b], minlength=n).astype(float)
        y = draw_labels(b).astype(float) if draw_labels else Y24.astype(float)
        full = nb_w(y, np.ones(n)) if draw_labels else None
        return nb_w(y, w), full

    R = pmap(one, B)
    arr = np.stack([r[0] for r in R])                                           # (B, M+1, T)
    pt = np.median(np.stack([r[1] for r in R]), 0) if draw_labels else nb_w(Y24.astype(float), np.ones(n))
    ptd = np.stack([r[1] for r in R]) if draw_labels else None
    allnames = names + ["treat_all"]
    lo, hi = pct(arr)
    res = {"thresholds": NBT.tolist(), "models": {}, "comparators": {}}
    for i, k in enumerate(allnames):
        res["models"][k] = {"at": {str(t): [float(pt[i, int(np.where(np.isclose(NBT, t))[0][0])]), float(lo[i, int(np.where(np.isclose(NBT, t))[0][0])]),
                                           float(hi[i, int(np.where(np.isclose(NBT, t))[0][0])])] for t in NB_REP}}
    for f in ("rate", "three"):
        res["comparators"][f] = {}
        for c in ("backbone", "generic", "reweight", "selection", "dann", "treat_all", "treat_none"):
            if c != "treat_none" and c not in allnames:
                continue
            i = allnames.index(f)
            if c == "treat_none":
                d, dpt = arr[:, i], pt[i]
            else:
                j = allnames.index(c)
                d = arr[:, i] - arr[:, j]
                dpt = pt[i] - pt[j] if ptd is None else np.median(ptd[:, i] - ptd[:, j], 0)
            dl, dh = pct(d)
            res["comparators"][f][c] = {"thresholds_point_nb_higher": int((dpt > 0).sum()), "ci_excludes_zero_total": int(((dl > 0) | (dh < 0)).sum()),
                                        "ci_excludes_zero_favouring_focal": int((dl > 0).sum()), "ci_excludes_zero_favouring_comparator": int((dh < 0).sum()),
                                        "n_thresholds": len(NBT)}
    log("net benefit done", label)
    return res


# ----------------------------------------------------------------------------------------------- eICU (tasks 3-5)
def eicu_part(e, low):
    names = list(TAGS_E)
    cl = e["site"][low]
    B = B_E
    P = np.stack([np.mean([np.load(f"{ROOT}/results/preds/{TAGS_E[k]}_s{s}.npz")["ext"] for s in SEEDS], 0)[low] for k in names]).astype(np.float64)
    thr = np.array([oof_threshold(TAGS_E[k]) for k in names])
    Y = np.stack([e[ep][low].astype(int) for ep in EPS])
    idxs = list(boot_idx(cl, B, np.random.RandomState(201)))
    log("eICU low:", int(low.sum()), "samples", len(np.unique(cl)), "hospitals; events", Y.sum(1).tolist())

    def work(b):
        return ev(Y, P, idxs[b], None, full=False)[0]

    R = np.stack(pmap(work, B))                                                  # (B, M, 4, 3)
    pt = ev(Y, P, None, None, full=False)[0]
    ix = {k: i for i, k in enumerate(names)}
    lo, hi = pct(R)
    res = {"models": {k: TAGS_E[k] for k in names}, "n": int(low.sum()), "hospitals": int(len(np.unique(cl))), "events": Y.sum(1).tolist(),
           "skipped_resamples": {e_: int(np.isnan(R[:, 0, j, 0]).sum()) for j, e_ in enumerate(EPS)}, "metrics": {}, "diffs": {}}
    for k in names:
        i = ix[k]
        res["metrics"][k] = {ep: {mt: [float(pt[i, j, q]), float(lo[i, j, q]), float(hi[i, j, q])] for q, mt in enumerate(MET[:3])} for j, ep in enumerate(EPS)}
    pairs = [("rate", "backbone"), ("three", "backbone"), ("rate_H", "backbone"), ("three_H", "backbone"), ("generic", "backbone"),
             ("rate", "rate_H"), ("three", "three_H"), ("rate", "generic"), ("three", "generic"), ("three", "rate")]
    pairs += [(f, c) for f in ("rate", "three") for c in ("reweight", "selection", "dann")]
    for f, c in pairs:
        d = R[:, ix[f]] - R[:, ix[c]]
        dl, dh = pct(d)
        dp = pt[ix[f]] - pt[ix[c]]
        res["diffs"][f"{f}-{c}"] = {ep: {mt: [float(dp[j, q]), float(dl[j, q]), float(dh[j, q])] for q, mt in enumerate(MET[:3])} for j, ep in enumerate(EPS)}
    log("eICU metrics done")
    keep = [k for k in names if k in ("backbone", "generic", "reweight", "selection", "dann", "rate", "three")]
    sel = [ix[k] for k in keep]
    stay = stay_part(e, low, cl, P[sel], thr[sel], B, 201, None, keep, None, "eICU")
    nbr = nb_part(Y[0], P[sel][:, :, 0], keep, idxs, int(low.sum()), B, None, "eICU")
    return res, stay, nbr


# ----------------------------------------------------------------------------------------------- markdown
def ci(x, d=3):
    return fmt(x[0], x[1], x[2], d)


def write_md(out):
    L = ["# Revision analysis: main full-data comparison (frozen five-seed models)", "",
         f"Generated by `src/rev_main_eval.py`; all numbers aggregate; 95% percentile intervals. Hallym: patient-cluster bootstrap B = {B_H}; "
         f"eICU-CRD low-testing tertile: hospital-cluster bootstrap B = {B_E}. Runtime {time.time() - T0:.0f} s.", ""]
    s = out["sanity"]
    L += ["## 1. Sanity check", "", f"Seed-mean of re-computed Hallym predictions vs `results/hallym_W_preds.npz` (max abs diff): "
          + ", ".join(f"{k} {v:.2e}" for k, v in s["max_abs_diff"].items()) + f". Criterion < 1e-4: **{'PASS' if s['pass'] else 'FAIL'}**.",
          f"DANN availability: {out['dann_note']}", "",
          f"Death-time construction: {json.dumps(out['hallym']['death_time'])}. Default-label reconstruction mismatches (y24,y48,y168,yhosp): "
          f"{out['hallym']['default_label_reconstruction_mismatches']}.", ""]
    H = out["hallym"]
    modes = {"a": "default labels, ensemble fixed", "b": "default labels, seed-inclusive", "c": "death-time draws, ensemble fixed",
             "d": "death-time draws, seed-inclusive"}
    L += ["## 2. Hallym metrics", ""]
    for m, desc in modes.items():
        md = H["modes"][m]
        L += [f"### Mode ({m}) {desc}", "", f"Skipped resamples (single-class): {md['skipped_resamples']}. Events default {md['events_default']}"
              + (f"; median under draws {md['events_median_under_draws']}" if md["events_median_under_draws"] else ""), ""]
        for ep in EPS:
            L += [f"**{ep}**", "", "| model | AUROC | AUPRC | O/E | intercept | slope | Brier |", "|---|---|---|---|---|---|---|"]
            for k, v in md["models"].items():
                x = v[ep]
                L.append(f"| {k} | " + " | ".join(ci(x[mt], 3) for mt in MET) + " |")
            L += ["", "Differences (first minus second):", "", "| contrast | dAUROC | dAUPRC | dO/E | dintercept | dslope | dBrier |", "|---|---|---|---|---|---|---|"]
            for k, v in md["diffs"].items():
                x = v[ep]
                L.append(f"| {k} | " + " | ".join(ci(x[mt], 3) for mt in MET) + " |")
            L.append("")
        L += [f"**Fixed threshold (q = 0.10 development OOF), y24, mode ({m})**", "", "| model | alert rate | sensitivity | PPV |", "|---|---|---|---|"]
        for k, v in md["thr_models"].items():
            L.append(f"| {k} | " + " | ".join(ci(v[t], 3) for t in THR) + " |")
        L += ["", "| contrast | d alert rate | d sensitivity | d PPV |", "|---|---|---|---|"]
        for k, v in md["thr_diffs"].items():
            L.append(f"| {k} | " + " | ".join(ci(v[t], 3) for t in THR) + " |")
        L.append("")
    L += ["## 3. Stay-level detection (y24, deployable q = 0.10)", "",
          "NEW = alert at a landmark with y24 = 1; OLD = early warning (any alert at or before the first positive landmark).", ""]
    for key, title in (("hallym_default", "Hallym, default labels"), ("hallym_draws", "Hallym, death-time draws"), ("eicu_low", "eICU-CRD low-testing, default labels")):
        st = out["stay"][key]
        L += [f"### {title}", "", f"Stays {st['stays']}, surviving stays {st['survivor_stays']}; event coding consistent within stay: {st['event_coding_consistent_within_stay']}", "",
              "| model | positive stays | detected NEW | sens NEW | lead NEW (h) | detected OLD | sens OLD | lead OLD (h) | surv. w/ alert | alerts/100 reassess | alerts/patient-day | episodes/100 pt-days |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in st["models"].items():
            L.append(f"| {k} | {v['positives'][0]:.0f} | {v['detected_new'][0]:.0f} | " + " | ".join(ci(v[s_], 3) if s_ not in ("lead_new_median_h", "lead_old_median_h") else ci(v[s_], 1)
                     for s_ in ("sens_new", "lead_new_median_h")) .replace(" | ", " | ") + f" | {v['detected_old'][0]:.0f} | "
                     + " | ".join(ci(v[s_], 3) if "lead" not in s_ else ci(v[s_], 1) for s_ in ("sens_old", "lead_old_median_h"))
                     + " | " + " | ".join(ci(v[s_], 3) for s_ in ("surv_alert_share", "alerts_per100_reassess", "alerts_per_patient_day", "episodes_per100_patient_days")) + " |")
        L += ["", "Differences:", "", "| contrast | d detected NEW | d sens NEW | d lead NEW | d sens OLD | d lead OLD | d surv. w/ alert | d alerts/100 | d alerts/pt-day | d episodes/100 pt-days |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in st["diffs"].items():
            L.append(f"| {k} | " + " | ".join(ci(v[s_], 3 if "lead" not in s_ else 1) for s_ in ("detected_new", "sens_new", "lead_new_median_h", "sens_old", "lead_old_median_h",
                                                                                              "surv_alert_share", "alerts_per100_reassess", "alerts_per_patient_day", "episodes_per100_patient_days")) + " |")
        L.append("")
    L += ["## 4. Net benefit (y24)", ""]
    for key, title in (("hallym_default", "Hallym, default labels"), ("hallym_draws", "Hallym, death-time draws"), ("eicu_low", "eICU-CRD low-testing")):
        nb = out["nb"][key]
        L += [f"### {title}", "", "| model | NB@0.05 | NB@0.10 | NB@0.15 | NB@0.20 |", "|---|---|---|---|---|"]
        for k, v in nb["models"].items():
            L.append(f"| {k} | " + " | ".join(ci(v["at"][str(t)], 4) for t in NB_REP) + " |")
        L += ["", "Thresholds (of 49) at which the focal model's point NB exceeds the comparator / 95% CI of the difference excludes zero (favouring focal / comparator):", "",
              "| focal | comparator | NB higher | CI excl. 0 (total) | favouring focal | favouring comparator |", "|---|---|---|---|---|---|"]
        for f, d in nb["comparators"].items():
            for c, v in d.items():
                L.append(f"| {f} | {c} | {v['thresholds_point_nb_higher']} | {v['ci_excludes_zero_total']} | {v['ci_excludes_zero_favouring_focal']} | {v['ci_excludes_zero_favouring_comparator']} |")
        L.append("")
    L += ["## 5. Cross-target matrix", "", "Own-target profile vs profile from the other target; AUROC / AUPRC with 95% CI; differences vs backbone.", ""]
    for tgt, title in (("hallym_default", "Hallym, default labels"), ("hallym_draws", "Hallym, death-time draws"), ("eicu_low", "eICU-CRD low-testing, default labels")):
        L += [f"### {title}", ""]
        if tgt.startswith("hallym"):
            md = H["modes"]["a" if tgt == "hallym_default" else "c"]
            mods = ["backbone", "generic", "rate", "three", "rate_E", "three_E"]
            src_m, src_d = md["models"], md["diffs"]
            vs = {"rate": "rate-backbone", "three": "three-backbone", "rate_E": "rate_E-backbone", "three_E": "three_E-backbone", "generic": "generic-backbone"}
            own = {"rate-rate_E": "own-cross rate", "three-three_E": "own-cross three"}
        else:
            md = out["eicu"]
            mods = ["backbone", "generic", "rate", "three", "rate_H", "three_H"]
            src_m = {k: {ep: v[ep] for ep in EPS} for k, v in md["metrics"].items()}
            src_d = md["diffs"]
            vs = {"rate": "rate-backbone", "three": "three-backbone", "rate_H": "rate_H-backbone", "three_H": "three_H-backbone", "generic": "generic-backbone"}
            own = {"rate-rate_H": "own-cross rate", "three-three_H": "own-cross three"}
        L += ["| model | " + " | ".join(f"{ep} AUROC | {ep} AUPRC" for ep in EPS) + " |", "|---" * 9 + "|"]
        for k in mods:
            L.append(f"| {k} | " + " | ".join(ci(src_m[k][ep][mt]) for ep in EPS for mt in ("auroc", "auprc")) + " |")
        L += ["", "| contrast | " + " | ".join(f"{ep} dAUROC | {ep} dAUPRC" for ep in EPS) + " |", "|---" * 9 + "|"]
        for k in mods[1:]:
            L.append(f"| {k} - backbone | " + " | ".join(ci(src_d[vs[k]][ep][mt]) for ep in EPS for mt in ("auroc", "auprc")) + " |")
        for c, lab in own.items():
            L.append(f"| {c} ({lab}) | " + " | ".join(ci(src_d[c][ep][mt]) for ep in EPS for mt in ("auroc", "auprc")) + " |")
        L.append("")
    if "eicu" in out:
        e = out["eicu"]
        L += ["## eICU-CRD low-testing: full metrics", "", f"n = {e['n']} landmarks, {e['hospitals']} hospitals, events {e['events']}; skipped {e['skipped_resamples']}", "",
              "| model | " + " | ".join(f"{ep} AUROC | {ep} AUPRC | {ep} O/E" for ep in EPS) + " |", "|---" * 13 + "|"]
        for k, v in e["metrics"].items():
            L.append(f"| {k} | " + " | ".join(ci(v[ep][mt], 3) for ep in EPS for mt in ("auroc", "auprc", "oe")) + " |")
        L += ["", "| contrast | " + " | ".join(f"{ep} dAUROC | {ep} dAUPRC" for ep in EPS) + " |", "|---" * 9 + "|"]
        for k, v in e["diffs"].items():
            L.append(f"| {k} | " + " | ".join(ci(v[ep][mt]) for ep in EPS for mt in ("auroc", "auprc")) + " |")
        L.append("")
    open(f"{ROOT}/paper/notes/rev_main_results.md", "w").write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------- main
def main():
    os.makedirs(REV, exist_ok=True)
    h = T.load("hallym_dyn")
    dann_ok = all(os.path.exists(f"{ROOT}/results/preds/WF_dan{t}_s{s}.pt") and os.path.exists(f"{ROOT}/results/preds/WF_dan{t}_s{s}.npz")
                  for t in "HE" for s in SEEDS)
    dann_note = ("full-data DANN WF_danH / WF_danE (seeds 2-6; src/dann_full_eval.py, results/dann_full_W.json) available and included"
                 if dann_ok else "DANN predictions not available")
    log(dann_note)
    HS = hallym_seed_preds(h)
    ref = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
    diff = {k: float(np.abs(HS[k].mean(0) - ref[k]).max()) for k in ("W_base", "W_gen", "W_propH", "W_thinH")}
    sanity = {"max_abs_diff": diff, "pass": bool(max(diff.values()) < 1e-4)}
    log("sanity", sanity)
    out = {"sanity": sanity, "dann_note": dann_note, "config": {"B_hallym": B_H, "B_eicu": B_E, "q": Q, "seeds": SEEDS, "nb_thresholds": NBT.tolist()}}
    if not sanity["pass"]:
        json.dump(out, open(f"{REV}/main_W.json", "w"), indent=1, default=float)
        raise SystemExit("sanity check failed")

    lo_h, hi_h, dinfo = death_time_construction(h)
    hres, draw_td, P_ens, thr, idxs, labels = hallym_part(h, HS, lo_h, hi_h, dinfo)
    out["hallym"] = hres
    names = list(TAGS_H)
    keep = [k for k in names if k in ("backbone", "generic", "reweight", "selection", "dann", "rate", "three")]
    sel = [names.index(k) for k in keep]
    ones = np.ones(len(h["y24"]), bool)
    y24_of = lambda td: labels(td)[0]
    out["stay"], out["nb"] = {}, {}
    out["stay"]["hallym_default"] = stay_part(h, ones, h["subject_id"], P_ens[sel], thr[sel], B_H, 101, draw_td, keep, y24_of, "H default")
    out["stay"]["hallym_draws"] = stay_part(h, ones, h["subject_id"], P_ens[sel], thr[sel], B_H, 101, draw_td, keep, y24_of, "H draws", draws=True)
    out["nb"]["hallym_default"] = nb_part(h["y24"].astype(int), P_ens[sel][:, :, 0], keep, idxs, len(ones), B_H, None, "H default")
    out["nb"]["hallym_draws"] = nb_part(h["y24"].astype(int), P_ens[sel][:, :, 0], keep, idxs, len(ones), B_H, lambda b: y24_of(draw_td(b)), "H draws")
    del h, HS
    e = T.load("eicu_dyn")
    low = low_tertile(e)
    for k in ("x", "m"):
        e.pop(k)
    ev_, stay_e, nb_e = eicu_part(e, low)
    out["eicu"], out["stay"]["eicu_low"], out["nb"]["eicu_low"] = ev_, stay_e, nb_e
    json.dump(out, open(f"{REV}/main_W.json", "w"), indent=1, default=float)
    write_md(out)
    log("written results/rev/main_W.json and paper/notes/rev_main_results.md")


if __name__ == "__main__":
    main()
