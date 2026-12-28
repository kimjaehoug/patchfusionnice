"""Revision analysis: defence of the Hallym death-time construction without relying on the last vital sign (frozen predictions only).

HALLYM  H0 primary mode c/d (reproduction)  H1 calendar-day outcomes cal1/cal2 (no death-time assumption)
        H2 vital-free uniform draws lo = max(death date 00:00, last landmark)  H3 ambiguity counts
eICU-CRD low-testing  E0 recorded death time (truth)  E1 Hallym primary rule after coarsening to the date
        E2 vital-free rule  E3 calendar-day outcomes; paired changes of each contrast versus E0.
Seeds: Hallym boot RS(101), draws RS(102), seed draws RS(103); eICU boot RS(201), draws RS(202), point draws RS(203).
Only aggregates are written: results/rev/deathtime_defense_W.json, paper/notes/rev_deathtime_defense.md."""
import os
os.environ.setdefault("REV_NPROC", "30")
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_main_eval as R
import train as T
from eval_hallym import boot_idx
from link_eval import low_tertile

ROOT, REV, SEEDS = R.ROOT, R.REV, R.SEEDS
B_H, B_E, NPT = 2000, 1000, 50
T0 = time.time()
LOGF = open(f"{REV}/deathtime_defense.log", "a")
MT = ["auroc", "auprc"]
HZ = ["24h", "48h"]


def log(*a):
    s = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n"); LOGF.flush()


NAMES_H = ["backbone", "generic", "rate", "three", "rate_E", "three_E"]
TAG_H = {"backbone": "W_base", "generic": "W_gen", "rate": "W_thinH", "three": "W_propH", "rate_E": "W_thinE", "three_E": "W_propE"}
PAIRS_H = [("rate", "backbone"), ("three", "backbone"), ("rate", "generic"), ("three", "generic"), ("three", "rate"),
           ("rate_E", "backbone"), ("three_E", "backbone")]
NAMES_E = ["backbone", "generic", "rate", "three"]
TAG_E = {"backbone": "W_base", "generic": "W_gen", "rate": "W_thinE", "three": "W_propE"}
PAIRS_E = PAIRS_H[:5]


# ------------------------------------------------------------------------------------------------ helpers
def evm(Y, P, idx):
    """Y (2, n) labels for the y24 / y48 prediction columns; P (M, n, 4). Returns (M, 2 horizons, 2 metrics)."""
    M = P.shape[0]
    out = np.full((M, 2, 2), np.nan)
    for j in range(2):
        y = Y[j] if idx is None else Y[j][idx]
        if y.min() == y.max():
            continue
        for m in range(M):
            p = P[m, :, j] if idx is None else P[m, idx, j]
            out[m, j] = (A(y, p), AP(y, p))
    return out


def pct(x):
    return np.nanpercentile(x, [2.5, 97.5], axis=0)


def pack(pt, lo, hi):
    return {HZ[j]: {MT[q]: [float(pt[j, q]), float(lo[j, q]), float(hi[j, q])] for q in range(2)} for j in range(2)}


def summarize(arr, pt, names, pairs, ptd=None):
    """arr (B, M, 2, 2) resample metrics; pt (M, 2, 2) point (ignored for models if ptd given); ptd (Bp, M, 2, 2) full-data metrics under draws."""
    ix = {k: i for i, k in enumerate(names)}
    lo, hi = pct(arr)
    ptm = pt if ptd is None else np.nanmedian(ptd, 0)
    out = {"skipped_resamples": {HZ[j]: int(np.isnan(arr[:, 0, j, 0]).sum()) for j in range(2)}, "models": {}, "contrasts": {}}
    for k in names:
        i = ix[k]
        out["models"][k] = pack(ptm[i], lo[i], hi[i])
    for f, c in pairs:
        d = arr[:, ix[f]] - arr[:, ix[c]]
        dl, dh = pct(d)
        dp = pt[ix[f]] - pt[ix[c]] if ptd is None else np.nanmedian(ptd[:, ix[f]] - ptd[:, ix[c]], 0)
        out["contrasts"][f"{f}-{c}"] = pack(dp, dl, dh)
    return out


# ------------------------------------------------------------------------------------------------ Hallym data
def hallym_intervals(h):
    """death_time_construction() of rev_main_eval, extended: returns death date, primary and vital-free lower bounds (hours from t0)."""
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
    lo_p = pd.to_datetime(pd.Series(np.where(from_last, np.maximum(t_death, day0), day0), index=coh.index))
    hi = day0 + pd.Timedelta(hours=24)
    ok = dead & coh["death_date"].notna() & (hi > day0)
    H = lambda x: ((x - coh["t0"]).dt.total_seconds() / 3600)[ok]
    lo_p_h, lo_f_h, hi_h = H(lo_p), H(day0), H(hi)
    sid = h["stay_id"].astype(str); L = h["landmark"].astype(float)
    maxL = pd.Series(L).groupby(sid).max().reindex(lo_p_h.index).fillna(-np.inf)
    info = {"deaths": int(dead.sum()), "with_interval": int(ok.sum()),
            "primary_lo_raised_to_last_landmark": int((lo_p_h < maxL).sum()), "vitalfree_lo_raised_to_last_landmark": int((lo_f_h < maxL).sum()),
            "primary_lo_from_vital_sign": int((from_last & ok).sum())}
    lo_p_h, lo_f_h = np.maximum(lo_p_h, maxL), np.maximum(lo_f_h, maxL)
    info["stays_lo_ge_hi_after_raise_primary"] = int((lo_p_h >= hi_h).sum())
    info["stays_lo_ge_hi_after_raise_vitalfree"] = int((lo_f_h >= hi_h).sum())
    return coh, lo_p_h, lo_f_h, hi_h, info


# ------------------------------------------------------------------------------------------------ Hallym analysis
def hallym(h):
    HS = dict(np.load(f"{REV}/hallym_seed_preds.npz"))
    n = len(h["y24"]); M = len(NAMES_H)
    coh, lo_p, lo_f, hi_h, dinfo = hallym_intervals(h)
    ref, _, _ = R.death_time_construction(h)[0], None, None
    dinfo["primary_lo_matches_rev_main_eval"] = bool(np.allclose(ref.values, lo_p.reindex(ref.index).values))
    log("hallym intervals", dinfo)
    sid = h["stay_id"].astype(str); L = h["landmark"].astype(float); dead = h["yhosp"] == 1
    pos_ok = pd.Index(lo_p.index).get_indexer(sid)
    miss = dead & (pos_ok < 0)
    td_def = np.where(dead, L + h["t_event"], np.nan)
    pk = np.maximum(pos_ok, 0)
    P_ens = np.stack([HS[TAG_H[k]].mean(0) for k in NAMES_H])
    P_seed = np.stack([HS[TAG_H[k]] for k in NAMES_H])
    idxs = list(boot_idx(h["subject_id"], B_H, np.random.RandomState(101)))
    SP = np.random.RandomState(103).randint(0, len(SEEDS), (B_H, M, len(SEEDS)))
    seedmix = lambda b: np.stack([P_seed[m, SP[b, m]].mean(0) for m in range(M)])
    out = {"info": dinfo, "n_rows": n, "n_stays": int(len(np.unique(sid))), "n_dead_rows": int(dead.sum()),
           "n_dead_stays": int(len(np.unique(sid[dead]))), "rows_dead_stay_without_interval": int(miss.sum()),
           "note_seed_draws": "mode b/d seed draws use RandomState(103).randint(0,5,(B,6,5)) for the six models of this script (rev_main_eval used nine models)"}

    # ---- H1 calendar-day outcomes
    t0 = coh["t0"].reindex(sid).values
    dL = (pd.to_datetime(pd.Series(t0)) + pd.to_timedelta(L.values if hasattr(L, "values") else L, unit="h")).dt.normalize().values
    ddate = coh["death_date"].reindex(sid).values
    dday = ((pd.to_datetime(pd.Series(ddate)) - pd.Series(dL)).dt.days).values.astype(float)       # NaN if date missing
    dead_np = np.asarray(dead)
    bad_neg = dead_np & (dday < 0)
    bad_nan = dead_np & np.isnan(dday)
    keep = ~(bad_neg | bad_nan)
    cal1 = (dead_np & np.isin(dday, (0, 1))).astype(int)
    cal2 = (dead_np & np.isin(dday, (0, 1, 2))).astype(int)
    Yc = np.stack([cal1, cal2])
    out["H1"] = {"rows_death_date_before_landmark_date": int(bad_neg.sum()), "rows_dead_missing_death_date": int(bad_nan.sum()),
                 "rows_used": int(keep.sum()), "events_rows": {"cal1": int(cal1[keep].sum()), "cal2": int(cal2[keep].sum())},
                 "events_stays": {"cal1": int(len(np.unique(sid[(cal1 == 1) & keep]))), "cal2": int(len(np.unique(sid[(cal2 == 1) & keep])))},
                 "events_default_rows": {"y24": int(h["y24"].sum()), "y48": int(h["y48"].sum())},
                 "days_between_landmark_date_and_death_date_dead_rows": {str(int(k)): int((dday[dead_np & ~np.isnan(dday)] == k).sum())
                                                                        for k in np.unique(dday[dead_np & ~np.isnan(dday)])}}
    kidx = np.where(keep)[0]
    log("H1", out["H1"])

    def w1(b):
        ii = idxs[b]; ii = ii[keep[ii]]
        return evm(Yc, P_ens, ii), evm(Yc, seedmix(b), ii)
    R1 = R.pmap(w1, B_H)
    pt1 = evm(Yc, P_ens, kidx)
    for m, nm in ((0, "a"), (1, "b")):
        out[f"H1_{nm}"] = summarize(np.stack([r[m] for r in R1]), pt1, NAMES_H, PAIRS_H)
    log("H1 done")

    # ---- H2 / H0 draws
    hi_a = hi_h.values
    U = np.random.RandomState(102).rand(B_H, len(hi_a))
    Ld = np.asarray(L, float)

    def labels(td):
        return np.stack([np.where(np.isnan(td), 0, ((td > Ld) & (td <= Ld + w)).astype(int)) for w in (24, 48)])

    def drawer(lo_a):
        wid = hi_a - lo_a
        def f(b):
            td = np.where(pos_ok >= 0, lo_a[pk] + U[b][pk] * wid[pk], np.nan)
            return np.where(miss, td_def, td)
        return f
    for tag, lo_s in (("H0", lo_p), ("H2", lo_f)):
        draw = drawer(lo_s.values)

        def w2(b):
            Yd = labels(draw(b)); ii = idxs[b]; Ps = seedmix(b)
            return evm(Yd, P_ens, ii), evm(Yd, Ps, ii), evm(Yd, P_ens, None), evm(Yd, Ps, None), Yd.sum(1)
        R2 = R.pmap(w2, B_H)
        evs = np.median(np.stack([r[4] for r in R2]), 0)
        for m, nm in ((0, "c"), (1, "d")):
            res = summarize(np.stack([r[m] for r in R2]), None, NAMES_H, PAIRS_H, ptd=np.stack([r[m + 2] for r in R2]))
            res["events_median_under_draws_rows"] = {"24h": float(evs[0]), "48h": float(evs[1])}
            out[f"{tag}_{nm}"] = res
        log(tag, "done")

    # ---- H3 ambiguity
    pos_rows = h["y24"].astype(int) == 1
    out["H3"] = {}
    for nm, lo_s in (("primary_lo", lo_p), ("vitalfree_lo", lo_f)):
        la, ha = lo_s.values[pk], hi_a[pk]
        amb = (pos_ok >= 0) & (la < Ld + 24) & (Ld + 24 < ha)
        out["H3"][nm] = {"rows": int(amb.sum()), "stays": int(len(np.unique(sid[amb]))), "share_of_all_rows": float(amb.mean()),
                         "share_of_dead_stay_rows": float(amb.sum() / dead_np.sum()),
                         "rows_with_default_y24_1": int((amb & np.asarray(pos_rows)).sum()),
                         "share_of_default_y24_positive_rows": float((amb & np.asarray(pos_rows)).sum() / np.asarray(pos_rows).sum()),
                         "n_all_rows": n, "n_dead_stay_rows": int(dead_np.sum()), "n_default_y24_positive_rows": int(np.asarray(pos_rows).sum())}
    log("H3", out["H3"])
    return out


# ------------------------------------------------------------------------------------------------ eICU
def eicu():
    e = T.load("eicu_dyn")
    low = low_tertile(e)
    for k in ("x", "m"):
        e.pop(k)
    stay, L = np.asarray(e["stay_id"])[low], np.asarray(e["landmark"], float)[low]
    te, ev = np.asarray(e["t_event"], float)[low], np.asarray(e["event"])[low]
    site = np.asarray(e["site"])[low]
    ydef = np.stack([e["y24"][low], e["y48"][low]]).astype(int)
    n = len(L)
    P = np.stack([np.mean([np.load(f"{ROOT}/results/preds/{TAG_E[k]}_s{s}.npz")["ext"] for s in SEEDS], 0)[low] for k in NAMES_E]).astype(np.float64)
    d = pd.read_parquet(f"{ROOT}/data/derived/eicu_deathtime.parquet").drop_duplicates("stay_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(d)), index=d.stay_id)
    si = pos.reindex(stay).fillna(-1).astype(int).values
    dead = ev == 1
    si[~dead] = -1
    has = si >= 0
    dtrue_s, ds_s, last_s = (d[c].astype(float).values for c in ("death_h_true", "day_start_h", "last_vital_h"))
    td_row = np.where(dead, L + te, np.inf)
    td_rec = td_row.copy()
    td_rec[has] = dtrue_s[si[has]]
    info = {"rows": int(n), "hospitals": int(len(np.unique(site))), "dead_rows": int(dead.sum()), "dead_rows_with_parquet": int(has.sum()),
            "dead_rows_without_parquet_use_cohort_death_time": int((dead & ~has).sum()),
            "max_abs_recorded_minus_cohort_death_h": float(np.abs(td_rec[has] - td_row[has]).max()) if has.any() else None}
    lab = lambda td: np.stack([((td > L) & (td <= L + w)).astype(int) for w in (24, 48)])
    Y0 = lab(td_rec)
    info["truth_label_mismatch_vs_dataset_y24_y48"] = (Y0 != ydef).sum(1).tolist()
    info["dead_rows_recorded_death_not_after_landmark"] = int((dead & (td_rec <= L)).sum())
    rowok = ~(dead & (td_rec <= L))
    info["rows_used"] = int(rowok.sum())
    info["events_truth_rows"] = Y0[:, rowok].sum(1).tolist()
    # per-stay structure of dead stays with recorded info
    us, inv = np.unique(si[has], return_inverse=True)           # unique parquet indices (dead stays present)
    rs = np.full(n, -1); rs[has] = inv
    maxL = np.full(len(us), -np.inf); np.maximum.at(maxL, inv, L[has])
    ds, dt, lv = ds_s[us], dtrue_s[us], last_s[us]
    hi = ds + 24
    use_v = ~np.isnan(lv) & (lv >= ds - 24)
    lo1 = np.maximum(np.maximum(ds, np.where(use_v, lv, ds)), maxL)
    lo2 = np.maximum(ds, maxL)
    info["dead_stays"] = int(len(us)); info["stays_lo_ge_hi_E1"] = int((lo1 >= hi).sum()); info["stays_lo_ge_hi_E2"] = int((lo2 >= hi).sum())
    info["stays_recorded_death_outside_date_window"] = int(((dt < ds) | (dt >= hi)).sum())
    info["stays_E1_lo_from_vital_sign"] = int((use_v & (lv > np.maximum(ds, maxL))).sum())
    # calendar-day outcomes (E3): days from landmark date to death date
    dayd = np.full(n, np.nan)
    dayd[has] = -np.floor((L[has] - ds_s[si[has]]) / 24.0)
    cal1 = np.where(has, np.isin(dayd, (0, 1)), Y0[0] == 1).astype(int)
    cal2 = np.where(has, np.isin(dayd, (0, 1, 2)), Y0[1] == 1).astype(int)
    info["rows_death_date_before_landmark_date"] = int((has & (dayd < 0)).sum())
    info["dead_rows_without_parquet_cal_from_truth"] = int((dead & ~has).sum())
    Y3 = np.stack([cal1, cal2])
    info["events_cal_rows"] = Y3[:, rowok].sum(1).tolist()
    log("eicu info", info)

    sel = np.where(rowok)[0]
    # restrict everything to the E0 row set
    Lr, hasr, rsr = L[sel], has[sel], rs[sel]
    P = P[:, sel]; Y0 = Y0[:, sel]; Y3 = Y3[:, sel]; site = site[sel]; tdr = td_rec[sel]
    Pf = P
    deadr = dead[sel]
    idxs = list(boot_idx(site, B_E, np.random.RandomState(201)))
    ns = len(us)
    U = np.random.RandomState(202).rand(B_E, ns)
    Up = np.random.RandomState(203).rand(NPT, ns)

    def td_of(lo, u):
        tds = lo + u * (hi - lo)
        return np.where(hasr, tds[np.maximum(rsr, 0)], tdr)

    labr = lambda td: np.stack([((td > Lr) & (td <= Lr + w)).astype(int) for w in (24, 48)])
    ix = {k: i for i, k in enumerate(NAMES_E)}

    def work(b):
        ii = idxs[b]
        t1, t2 = td_of(lo1, U[b]), td_of(lo2, U[b])
        return [evm(Yx, Pf, ii) for Yx in (Y0, labr(t1), labr(t2), Y3)]

    log("eicu bootstrap", B_E)
    Rb = R.pmap(work, B_E)
    arr = [np.stack([r[k] for r in Rb]) for k in range(4)]      # truth, E1, E2, E3

    def ptwork(b):
        out = []; st = []
        for lo in (lo1, lo2):
            td = td_of(lo, Up[b])
            Yx = labr(td)
            out.append(evm(Yx, Pf, None))
            dm = deadr
            st.append([float((Yx[0][dm] != Y0[0][dm]).mean()), float(np.median(np.abs(td[hasr] - tdr[hasr]))),
                       int((dm & (td <= Lr)).sum())])
        return out, st
    Rp = R.pmap(ptwork, NPT)
    pt_truth = evm(Y0, Pf, None); pt_cal = evm(Y3, Pf, None)
    ptd = {1: np.stack([r[0][0] for r in Rp]), 2: np.stack([r[0][1] for r in Rp])}
    stats = np.array([r[1] for r in Rp])                          # (NPT, 2 rules, 3)
    res = {"info": info}
    res["E0"] = summarize(arr[0], pt_truth, NAMES_E, PAIRS_E)
    res["E3"] = summarize(arr[3], pt_cal, NAMES_E, PAIRS_E)
    res["E1"] = summarize(arr[1], None, NAMES_E, PAIRS_E, ptd=ptd[1])
    res["E2"] = summarize(arr[2], None, NAMES_E, PAIRS_E, ptd=ptd[2])
    for r_, k in ((1, "E1"), (2, "E2")):
        res[k]["share_dead_rows_y24_label_differs_mean"] = float(stats[:, r_ - 1, 0].mean())
        res[k]["median_abs_death_time_error_h_mean_over_draws"] = float(stats[:, r_ - 1, 1].mean())
        res[k]["draw_rows_not_after_landmark_total_over_draws"] = int(stats[:, r_ - 1, 2].sum())
    # paired changes of each contrast versus truth
    def cdiff(a, pt_):
        return np.stack([a[:, ix[f]] - a[:, ix[c]] for f, c in PAIRS_E], 1), np.stack([pt_[ix[f]] - pt_[ix[c]] for f, c in PAIRS_E])
    ct, ctp = cdiff(arr[0], pt_truth)
    res["changes_vs_E0"] = {}
    for k, a_, pd_ in (("E1", arr[1], ptd[1]), ("E2", arr[2], ptd[2]), ("E3", arr[3], None)):
        cr, _ = cdiff(a_, None if False else pt_truth)        # resample-level contrasts under the rule
        ch = cr - ct
        lo_, hi_ = pct(ch)
        if pd_ is None:
            pnt = np.stack([pt_cal[ix[f]] - pt_cal[ix[c]] for f, c in PAIRS_E]) - ctp
        else:
            pnt = np.nanmedian(np.stack([pd_[:, ix[f]] - pd_[:, ix[c]] for f, c in PAIRS_E], 1) - ctp[None], 0)
        res["changes_vs_E0"][k] = {f"{f}-{c}": pack(pnt[i], lo_[i], hi_[i]) for i, (f, c) in enumerate(PAIRS_E)}
    log("eicu done")
    return res


# ------------------------------------------------------------------------------------------------ markdown
def f3(x, d=3, sign=False):
    s = f"{x[0]:+.{d}f}" if sign else f"{x[0]:.{d}f}"
    return f"{s} ({x[1]:+.{d}f}, {x[2]:+.{d}f})" if sign else f"{s} ({x[1]:.{d}f}, {x[2]:.{d}f})"


def tab(res, keys=None, kind="contrasts", labels=None):
    L = ["| " + kind + " | 24h AUROC | 24h AUPRC | 48h AUROC | 48h AUPRC |", "|---|---|---|---|---|"]
    sg = kind != "models"
    for k, v in res[kind].items():
        L.append(f"| {k} | " + " | ".join(f3(v[h][m], 3, sg) for h in HZ for m in MT) + " |")
    return L


def write_md(out):
    H, E = out["hallym"], out["eicu"]
    L = ["# Revision: death-time defence without the last vital sign", "",
         "Frozen five-seed predictions. 95% percentile CIs. Hallym: patient-cluster bootstrap B=2000; eICU-CRD low-testing: hospital-cluster bootstrap B=1000. "
         "In H1 and E3 the 24h/48h columns score cal1/cal2 (calendar-day outcomes) with the y24/y48 prediction columns; elsewhere 24h/48h are the usual horizons. "
         f"Runtime {time.time() - T0:.0f} s.", "", "## Hallym", "", f"Info: {json.dumps(H['info'])}", "",
         f"Rows {H['n_rows']}, stays {H['n_stays']}, dead rows {H['n_dead_rows']} / stays {H['n_dead_stays']}; dead-stay rows without interval {H['rows_dead_stay_without_interval']}. {H['note_seed_draws']}.", ""]
    h1 = H["H1"]
    L += ["### H1 calendar-day outcomes", "", f"{json.dumps(h1)}", ""]
    for key, ttl in (("H0_c", "H0 primary rule, mode c (ensemble fixed)"), ("H0_d", "H0 primary rule, mode d (seed-inclusive)"),
                     ("H1_a", "H1 calendar, mode a"), ("H1_b", "H1 calendar, mode b (seed-inclusive)"),
                     ("H2_c", "H2 vital-free draws, mode c"), ("H2_d", "H2 vital-free draws, mode d")):
        r = H[key]
        L += [f"### {ttl}", ""] + (["Median events under draws: " + json.dumps(r["events_median_under_draws_rows"]), ""] if "events_median_under_draws_rows" in r else [])
        L += tab(r, kind="models") + [""] + tab(r) + [""]
    L += ["### H3 ambiguity (rows whose 24-h label is not determined by the date: lo < L+24 < hi)", "", "| lo | rows | stays | share all rows | share dead-stay rows | rows y24=1 | share y24-positive rows |", "|---|---|---|---|---|---|---|"]
    for k, v in H["H3"].items():
        L.append(f"| {k} | {v['rows']} | {v['stays']} | {v['share_of_all_rows']:.4f} | {v['share_of_dead_stay_rows']:.3f} | {v['rows_with_default_y24_1']} | {v['share_of_default_y24_positive_rows']:.3f} |")
    L += ["", "## eICU-CRD low-testing", "", f"Info: {json.dumps(E['info'])}", ""]
    for key, ttl in (("E0", "E0 truth (recorded death time)"), ("E1", "E1 Hallym primary rule on the death date"), ("E2", "E2 vital-free rule"), ("E3", "E3 calendar-day outcomes")):
        r = E[key]
        extra = ""
        if key in ("E1", "E2"):
            extra = (f"Mean share of dead rows with changed 24-h label {r['share_dead_rows_y24_label_differs_mean']:.3f}; mean (over draws) median |drawn - recorded| "
                     f"death time {r['median_abs_death_time_error_h_mean_over_draws']:.2f} h; draws not after landmark (should be 0): {r['draw_rows_not_after_landmark_total_over_draws']}.")
        L += [f"### {ttl}", "", extra, ""] + tab(r, kind="models") + [""] + tab(r) + [""]
    L += ["### Change in each contrast versus E0 (rule minus truth, paired within resample)", ""]
    for k, v in E["changes_vs_E0"].items():
        L += [f"**{k}**", "", "| contrast | 24h dAUROC | 24h dAUPRC | 48h dAUROC | 48h dAUPRC |", "|---|---|---|---|---|"]
        for c, x in v.items():
            L.append(f"| {c} | " + " | ".join(f3(x[h][m], 3, True) for h in HZ for m in MT) + " |")
        L.append("")
    os.makedirs(f"{ROOT}/paper/notes", exist_ok=True)
    open(f"{ROOT}/paper/notes/rev_deathtime_defense.md", "w").write("\n".join(L) + "\n")


def main():
    h = T.load("hallym_dyn")
    out = {"config": {"B_hallym": B_H, "B_eicu": B_E, "n_point_draws_eicu": NPT, "nproc": R.NPROC, "seeds": list(SEEDS)}}
    out["hallym"] = hallym(h)
    del h
    out["eicu"] = eicu()
    json.dump(out, open(f"{REV}/deathtime_defense_W.json", "w"), indent=1, default=float)
    write_md(out)
    log("written results/rev/deathtime_defense_W.json and paper/notes/rev_deathtime_defense.md")


if __name__ == "__main__":
    main()
