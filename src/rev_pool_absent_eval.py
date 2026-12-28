"""Pooled-profile and absent-only re-observation models (W_poolThin, W_poolProp, W_absentH, W_absentE) vs existing comparators.
Reuses rev_main_eval machinery (same seeds for patient bootstrap RS(101), death-time draws RS(102), eICU hospital bootstrap RS(201)).
Writes results/rev/pool_absent_W.json (aggregates only) and paper/notes/rev_pool_absent.md."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_main_eval as R
from rev_main_eval import (T, ROOT, REV, SEEDS, EPS, pct, ev, pmap, oof_threshold, death_time_construction, log, boot_idx, low_tertile, frozen_preds)
import pandas as pd

NEW_H = {"poolThin": "W_poolThin", "poolProp": "W_poolProp", "absentH": "W_absentH"}
NEW_E = {"poolThin": "W_poolThin", "poolProp": "W_poolProp", "absentE": "W_absentE"}
OLD_H = {"backbone": "W_base", "rate": "W_thinH", "three": "W_propH", "rate_E": "W_thinE", "three_E": "W_propE"}
OLD_E = {"backbone": "W_base", "rate": "W_thinE", "three": "W_propE", "rate_H": "W_thinH", "three_H": "W_propH"}
MET3 = ["auroc", "auprc", "oe"]
B_H, B_E = R.B_H, R.B_E
CACHE = f"{REV}/pool_absent_seed_preds.npz"


def new_preds(h):
    HS = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
    st = None
    for tag in NEW_H.values():
        if tag in HS: continue
        if st is None:
            d = T.load("mimic_dyn"); st = T.fit_stats(d["x"]); del d
        HS[tag] = np.stack([frozen_preds(f"{tag}_s{s}", h, st, "cpu") for s in SEEDS]).astype(np.float32)
        log("frozen preds", tag, HS[tag].shape); np.savez(CACHE, **HS)
    return HS


def tri(pt, lo, hi, i, j):
    return {mt: [float(pt[i, j, q]), float(lo[i, j, q]), float(hi[i, j, q])] for q, mt in enumerate(MET3)}


def build(names, arr, pnt, pnt_med, mode_med, pairs):
    """arr (B,M,4,3); pnt (M,4,3) point; pnt_med (B,M,4,3) full-data under draw for diffs in c/d (or None)."""
    ix = {k: i for i, k in enumerate(names)}
    lo, hi = pct(arr)
    models = {k: {e: tri(pnt, lo, hi, ix[k], j) for j, e in enumerate(EPS)} for k in names}
    diffs = {}
    for f, c in pairs:
        d = arr[:, ix[f]] - arr[:, ix[c]]
        dl, dh = pct(d)
        dp = pnt[ix[f]] - pnt[ix[c]] if pnt_med is None else np.nanmedian(pnt_med[:, ix[f]] - pnt_med[:, ix[c]], 0)
        diffs[f"{f}-{c}"] = {e: {mt: [float(dp[j, q]), float(dl[j, q]), float(dh[j, q])] for q, mt in enumerate(MET3)} for j, e in enumerate(EPS)}
    return models, diffs


def thr_block(names, tarr, tpt):
    lo, hi = pct(tarr)
    return {k: {t: [float(tpt[i, q]), float(lo[i, q]), float(hi[i, q])] for q, t in enumerate(R.THR)} for i, k in enumerate(names)}


def main():
    h = T.load("hallym_dyn")
    HS = dict(np.load(f"{REV}/hallym_seed_preds.npz"))
    HS.update(new_preds(h))
    ref = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
    chk = float(np.abs(HS["W_base"].mean(0) - ref["W_base"]).max())
    log("backbone vs hallym_W_preds", chk)
    cache_main = dict(np.load(f"{REV}/hallym_seed_preds.npz"))
    # backbone cache consistency (cache is the same file; also compare to the main_W reference ensemble)
    lo_h, hi_h, dinfo = death_time_construction(h)
    n = len(h["y24"])
    tags = {**OLD_H, **NEW_H}
    names = list(tags); M = len(names); ix = {k: i for i, k in enumerate(names)}
    L = h["landmark"].astype(float); sid = h["stay_id"].astype(str)
    pos_ok = pd.Index(lo_h.index).get_indexer(sid)
    lo_a, hi_a = lo_h.values, hi_h.values
    td_def = np.where(h["yhosp"] == 1, L + h["t_event"], np.nan)
    HZ = (24, 48, 168)
    def labels(td):
        return np.stack([np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int)) for w in HZ] + [h["yhosp"].astype(int)])
    Y0 = np.stack([h[e].astype(int) for e in EPS])
    miss = (h["yhosp"] == 1) & (pos_ok < 0)
    U = np.random.RandomState(102).rand(B_H, len(lo_a))
    SP = np.random.RandomState(103).randint(0, len(SEEDS), (B_H, M, len(SEEDS)))
    pk = np.maximum(pos_ok, 0)
    def draw_td(b):
        td = np.where(pos_ok >= 0, lo_a[pk] + U[b][pk] * (hi_a - lo_a)[pk], np.nan)
        return np.where(miss, td_def, td)
    P_ens = np.stack([HS[tags[k]].mean(0) for k in names]).astype(np.float64)
    P_seed = np.stack([HS[tags[k]] for k in names])
    thr = np.array([oof_threshold(tags[k]) for k in names])
    idxs = list(boot_idx(h["subject_id"], B_H, np.random.RandomState(101)))
    def seedmix(b):
        return np.stack([P_seed[m, SP[b, m]].mean(0) for m in range(M)]).astype(np.float64)
    def work(b):
        ii = idxs[b]; Yd = labels(draw_td(b)); Ps = seedmix(b)
        return {"a": ev(Y0, P_ens, ii, thr, False), "c": ev(Yd, P_ens, ii, thr, False), "d": ev(Yd, Ps, ii, thr, False),
                "cp": ev(Yd, P_ens, None, thr, False), "dp": ev(Yd, Ps, None, thr, False)}
    log("Hallym resamples", B_H)
    RR = pmap(work, B_H)
    pt_a = ev(Y0, P_ens, None, thr, False)
    pairsH = [("poolThin", "backbone"), ("poolProp", "backbone"), ("absentH", "backbone"), ("poolThin", "rate"), ("poolProp", "three"),
              ("rate", "absentH"), ("three", "absentH"), ("poolThin", "rate_E"), ("poolProp", "three_E"), ("rate", "backbone"), ("three", "backbone")]
    out = {"hallym": {}, "eicu": None, "thresholds": {}, "config": {"B_hallym": B_H, "B_eicu": B_E, "q": R.Q, "seeds": list(SEEDS),
           "hallym_tags": tags, "backbone_vs_hallym_W_preds_max_abs": chk, "death_time": dinfo}}
    for m in "acd":
        arr = np.stack([r[m][0] for r in RR]); tarr = np.stack([r[m][1] for r in RR])
        if m == "a":
            pnt, tpt, pm = pt_a[0], pt_a[1], None
        else:
            k = m + "p"
            pm = np.stack([r[k][0] for r in RR]); tm = np.stack([r[k][1] for r in RR])
            pnt, tpt = np.nanmedian(pm, 0), np.nanmedian(tm, 0)
        models, diffs = build(names, arr, pnt, pm, m, pairsH)
        out["hallym"][m] = {"skipped_resamples": {e: int(np.isnan(arr[:, 0, j, 0]).sum()) for j, e in enumerate(EPS)},
                            "models": models, "diffs": diffs}
        out["thresholds"][f"hallym_{m}"] = thr_block(names, tarr[..., :], tpt)
        out["thresholds"][f"hallym_{m}"] = {k: v for k, v in out["thresholds"][f"hallym_{m}"].items()}
    out["thresholds"]["hallym_t10"] = dict(zip(names, thr.tolist()))
    del h, HS, U, P_seed, idxs, RR
    # eICU
    e = T.load("eicu_dyn"); low = low_tertile(e)
    for k in ("x", "m"): e.pop(k)
    tagsE = {**OLD_E, **NEW_E}; namesE = list(tagsE); ixE = {k: i for i, k in enumerate(namesE)}
    cl = e["site"][low]
    P = np.stack([np.mean([np.load(f"{ROOT}/results/preds/{tagsE[k]}_s{s}.npz")["ext"] for s in SEEDS], 0)[low] for k in namesE]).astype(np.float64)
    thrE = np.array([oof_threshold(tagsE[k]) for k in namesE])
    Y = np.stack([e[ep][low].astype(int) for ep in EPS])
    idE = list(boot_idx(cl, B_E, np.random.RandomState(201)))
    def workE(b): return ev(Y, P, idE[b], thrE, False)
    log("eICU resamples", B_E)
    RE = pmap(workE, B_E)
    arr = np.stack([r[0] for r in RE]); tarr = np.stack([r[1] for r in RE]); pt = ev(Y, P, None, thrE, False)
    pairsE = [("poolThin", "backbone"), ("poolProp", "backbone"), ("absentE", "backbone"), ("poolThin", "rate"), ("poolProp", "three"),
              ("rate", "absentE"), ("three", "absentE"), ("poolThin", "rate_H"), ("poolProp", "three_H"), ("rate", "backbone"), ("three", "backbone")]
    models, diffs = build(namesE, arr, pt[0], None, "a", pairsE)
    out["eicu"] = {"n": int(low.sum()), "hospitals": int(len(np.unique(cl))), "events": Y.sum(1).tolist(), "tags": tagsE,
                   "skipped_resamples": {e_: int(np.isnan(arr[:, 0, j, 0]).sum()) for j, e_ in enumerate(EPS)}, "models": models, "diffs": diffs}
    out["thresholds"]["eicu"] = thr_block(namesE, tarr, pt[1])
    out["thresholds"]["eicu_t10"] = dict(zip(namesE, thrE.tolist()))
    out["notes"] = ("Aggregates only. Hallym: patient-cluster bootstrap B=2000 (RS 101); modes a default labels / c death-time draws (RS 102, one draw per resample, same as rev_main_eval; "
                    "point = median over resamples of full-data metric) / d draws + seed resampling (RS 103, drawn for this model set so seed draws differ from main_W). Ensemble = mean over seeds 2-6. "
                    "eICU low-testing tertile: hospital-cluster bootstrap B=1000 (RS 201). Thresholds: q=0.10 of development OOF y24; thresholds block gives alert_rate/sensitivity/ppv at y24. "
                    "Diff names 'f-c' = f minus c. rate/three = W_thinH/W_propH at Hallym and W_thinE/W_propE at eICU; rate_E/three_E (Hallym) and rate_H/three_H (eICU) cross-target.")
    json.dump(out, open(f"{REV}/pool_absent_W.json", "w"), indent=1, default=float)
    write_md(out)
    log("done")


def c3(x, d=3): return f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"


def write_md(o):
    L = ["# Pooled-profile and absent-only re-observation models", "",
         "Generated by `src/rev_pool_absent_eval.py`; aggregates only; 95% percentile intervals. Hallym: patient-cluster bootstrap B=2000; eICU low-testing: hospital-cluster bootstrap B=1000. Seeds 2-6 ensemble, frozen, no recalibration.", ""]
    def tab(title, models, ms, eps, mts=("auroc", "auprc", "oe")):
        L.extend([f"**{title}**", "", "| model | " + " | ".join(f"{ep} {mt}" for ep in eps for mt in mts) + " |", "|---" * (1 + len(eps) * len(mts)) + "|"])
        for k in ms:
            L.append(f"| {k} | " + " | ".join(c3(models[k][ep][mt]) for ep in eps for mt in mts) + " |")
        L.append("")
    def dtab(title, diffs, eps):
        L.extend([f"**{title}**", "", "| contrast | " + " | ".join(f"{ep} dAUROC | {ep} dAUPRC" for ep in eps) + " |", "|---" * (1 + 2 * len(eps)) + "|"])
        for k, v in diffs.items():
            L.append(f"| {k} | " + " | ".join(c3(v[ep][mt]) for ep in eps for mt in ("auroc", "auprc")) + " |")
        L.append("")
    for m, d in (("a", "default labels"), ("c", "death-time draws")):
        H = o["hallym"][m]
        L += [f"## Hallym, mode {m} ({d})", ""]
        tab("Models, 24 h and 48 h", H["models"], list(H["models"]), ["y24", "y48"])
        dtab("Differences (first minus second)", H["diffs"], ["y24", "y48"])
    E = o["eicu"]
    L += [f"## eICU-CRD low-testing tertile (n={E['n']}, {E['hospitals']} hospitals)", ""]
    tab("Models, 24 h and 48 h", E["models"], list(E["models"]), ["y24", "y48"])
    dtab("Differences (first minus second)", E["diffs"], ["y24", "y48"])
    L += ["## Fixed threshold (q=0.10 dev OOF), y24", "", "| target | model | alert rate | sensitivity | PPV |", "|---|---|---|---|---|"]
    for key, lab in (("hallym_a", "Hallym a"), ("hallym_c", "Hallym c"), ("eicu", "eICU low")):
        for k, v in o["thresholds"][key].items():
            L.append(f"| {lab} | {k} | " + " | ".join(c3(v[t]) for t in ("alert_rate", "sensitivity", "ppv")) + " |")
    L += ["", "## Interpretation", "", "INTERP_PLACEHOLDER", ""]
    open(f"{ROOT}/paper/notes/rev_pool_absent.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
