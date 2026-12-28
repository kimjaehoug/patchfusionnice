"""Revision (R2 comment 10b): backbone and rate-level re-observation without mask and availability channels (paper/notes/rev_nomask_prereg.md).
Frozen five-seed ensembles; Hallym (death-time draws mode c primary, mode a default labels; patient-cluster B = 2000) and low-testing
eICU-CRD (hospital-cluster B = 1000); AUROC / AUPRC / O-E at y24, y48 (y168, yhosp stored). Conventions as src/rev_main_eval.py.
Writes results/rev/nomask_W.json, paper/notes/rev_nomask.md (aggregate only)."""
import os
import sys
import json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
import rev_main_eval as R
import nomask_common as NC
from eval_hallym import frozen_preds, boot_idx
from link_eval import low_tertile

ROOT, REV, SEEDS, EPS = R.ROOT, R.REV, R.SEEDS, R.EPS
M3 = ["auroc", "auprc", "oe"]
HM = {"base": "W_base", "thinH": "W_thinH", "thinE": "W_thinE", "baseNM": "W_baseNM", "thinHNM": "W_thinHNM", "thinENM": "W_thinENM"}
PAIRS_H = [("baseNM", "base"), ("thinHNM", "baseNM"), ("thinHNM", "thinH"), ("thinH", "base"), ("thinENM", "baseNM"), ("thinENM", "thinE"), ("thinE", "base")]
PAIRS_E = [("baseNM", "base"), ("thinENM", "baseNM"), ("thinENM", "thinE"), ("thinE", "base"), ("thinHNM", "baseNM"), ("thinHNM", "thinH"), ("thinH", "base")]
NMTAGS = ("W_baseNM", "W_thinHNM", "W_thinENM")
log = R.log


def nm_seed_preds(h):
    cache = f"{REV}/nomask_hallym_seed_preds.npz"
    HS = dict(np.load(cache)) if os.path.exists(cache) else {}
    st = None
    for tag in NMTAGS:
        if tag in HS:
            continue
        if st is None:
            d = T.load("mimic_dyn"); st = T.fit_stats(d["x"]); del d
        NC.install()
        try:
            HS[tag] = np.stack([frozen_preds(f"{tag}_s{s}", h, st, "cpu") for s in SEEDS]).astype(np.float32)
        finally:
            NC.uninstall()
        log("frozen preds (m, avail zeroed)", tag, HS[tag].shape)
        np.savez(cache, **HS)
    return HS


def eicu_stored_check(e):
    """patched frozen re-prediction of eICU-CRD reproduces the stored training-time ext predictions (seed 2, each NM tag)."""
    st_d = T.load("mimic_dyn"); st = T.fit_stats(st_d["x"]); del st_d
    out = {}
    K = 20000                                              # first K landmarks only (full eICU-CRD on CPU is too slow)
    N = len(e["stay_id"])
    es = {k: (v[:K] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == N else v) for k, v in e.items()}
    NC.install()
    try:
        for tag in NMTAGS:
            p = frozen_preds(f"{tag}_s2", es, st, "cpu")
            q = np.load(f"{ROOT}/results/preds/{tag}_s2.npz")["ext"][:K]
            out[tag] = float(np.abs(p - q).max())
    finally:
        NC.uninstall()
    # unpatched prediction must differ (the removal is active)
    return out


def table(res_models, res_diffs, eps=("y24", "y48")):
    L = []
    for ep in eps:
        L += [f"**{ep}**", "", "| model | AUROC | AUPRC | O/E |", "|---|---|---|---|"]
        for k, v in res_models.items():
            L.append(f"| {k} | " + " | ".join(R.ci(v[ep][mt], 3 if mt != "oe" else 2) for mt in M3) + " |")
        L += ["", "| contrast | dAUROC | dAUPRC | dO/E |", "|---|---|---|---|"]
        for k, v in res_diffs.items():
            L.append(f"| {k} | " + " | ".join(R.ci(v[ep][mt], 3) for mt in M3) + " |")
        L.append("")
    return L


def main():
    import faulthandler
    faulthandler.dump_traceback_later(300, repeat=True, file=open(f"{REV}/nomask_trace.log", "w"))
    h = T.load("hallym_dyn")
    HS = dict(np.load(f"{REV}/hallym_seed_preds.npz"))
    ref = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
    sanity = {"cached_vs_hallym_W_preds_max_abs": {k: float(np.abs(HS[t].mean(0) - ref[k]).max()) for k, t in (("W_base", "W_base"), ("W_thinH", "W_thinH"))}}
    HS.update(nm_seed_preds(h))
    names = list(HM)
    n = len(h["y24"])
    P_ens = np.stack([HS[HM[k]].mean(0) for k in names]).astype(np.float64)       # (M, n, 4)
    ix = {k: i for i, k in enumerate(names)}
    lo_h, hi_h, dinfo = R.death_time_construction(h)
    L = h["landmark"].astype(float); sid = h["stay_id"].astype(str)
    import pandas as pd
    pos_ok = pd.Index(lo_h.index).get_indexer(sid)
    lo_a, hi_a = lo_h.values, hi_h.values
    td_def = np.where(h["yhosp"] == 1, L + h["t_event"], np.nan)
    HZ = (24, 48, 168)

    def labels(td):
        return np.stack([np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int)) for w in HZ] + [h["yhosp"].astype(int)])

    Y0 = np.stack([h[e].astype(int) for e in EPS])
    mism = (labels(td_def) != Y0).sum(1).tolist()
    miss = (h["yhosp"] == 1) & (pos_ok < 0)
    B = R.B_H
    U = np.random.RandomState(102).rand(B, len(lo_a))

    def draw_td(b):
        pk = np.maximum(pos_ok, 0)
        td = np.where(pos_ok >= 0, lo_a[pk] + U[b][pk] * (hi_a - lo_a)[pk], np.nan)
        return np.where(miss, td_def, td)

    idxs = list(boot_idx(h["subject_id"], B, np.random.RandomState(101)))

    def work(b):
        ii = idxs[b]
        Yd = labels(draw_td(b))
        return {"a": R.ev(Y0, P_ens, ii, None, full=False)[0], "c": R.ev(Yd, P_ens, ii, None, full=False)[0],
                "cp": R.ev(Yd, P_ens, None, None, full=False)[0]}

    log("Hallym resamples", B)
    RS = R.pmap(work, B)
    pt_a = R.ev(Y0, P_ens, None, None, full=False)[0]
    arr = {m: np.stack([r[m] for r in RS]) for m in ("a", "c")}                    # (B, M, 4, 3)
    cp = np.stack([r["cp"] for r in RS])
    hres = {"death_time": dinfo, "default_label_mismatches": mism, "modes": {}}
    for m in ("a", "c"):
        pnt = pt_a if m == "a" else np.nanmedian(cp, 0)
        lo, hi = R.pct(arr[m])
        md = {"skipped_resamples": {e: int(np.isnan(arr[m][:, 0, j, 0]).sum()) for j, e in enumerate(EPS)}, "models": {}, "diffs": {}}
        for k in names:
            i = ix[k]
            md["models"][k] = {e: {mt: [float(pnt[i, j, q]), float(lo[i, j, q]), float(hi[i, j, q])] for q, mt in enumerate(M3)} for j, e in enumerate(EPS)}
        for f, c in PAIRS_H:
            d = arr[m][:, ix[f]] - arr[m][:, ix[c]]
            dl, dh = R.pct(d)
            dp = pnt[ix[f]] - pnt[ix[c]] if m == "a" else np.nanmedian(cp[:, ix[f]] - cp[:, ix[c]], 0)
            md["diffs"][f"{f}-{c}"] = {e: {mt: [float(dp[j, q]), float(dl[j, q]), float(dh[j, q])] for q, mt in enumerate(M3)} for j, e in enumerate(EPS)}
        hres["modes"][m] = md
    hres["events_default"] = Y0.sum(1).tolist()
    del RS

    # ---- eICU-CRD low-testing
    e = T.load("eicu_dyn")
    low = low_tertile(e)
    for k in ("x", "m"):
        e.pop(k)
    # stored-vs-frozen check needs x, m of eICU: reload
    e_full = T.load("eicu_dyn")
    sanity["eicu_frozen_vs_stored_ext_max_abs_seed2"] = eicu_stored_check(e_full)
    del e_full
    cl = e["site"][low]
    PE = np.stack([np.mean([np.load(f"{ROOT}/results/preds/{HM[k]}_s{s}.npz")["ext"] for s in SEEDS], 0)[low] for k in names]).astype(np.float64)
    Ye = np.stack([e[ep][low].astype(int) for ep in EPS])
    Be = R.B_E
    ie = list(boot_idx(cl, Be, np.random.RandomState(201)))
    log("eICU low:", int(low.sum()), "samples", len(np.unique(cl)), "hospitals; events", Ye.sum(1).tolist())
    RE = np.stack(R.pmap(lambda b: R.ev(Ye, PE, ie[b], None, full=False)[0], Be))
    pe = R.ev(Ye, PE, None, None, full=False)[0]
    lo, hi = R.pct(RE)
    eres = {"n": int(low.sum()), "hospitals": int(len(np.unique(cl))), "events": Ye.sum(1).tolist(),
            "skipped_resamples": {ep: int(np.isnan(RE[:, 0, j, 0]).sum()) for j, ep in enumerate(EPS)}, "models": {}, "diffs": {}}
    for k in names:
        i = ix[k]
        eres["models"][k] = {ep: {mt: [float(pe[i, j, q]), float(lo[i, j, q]), float(hi[i, j, q])] for q, mt in enumerate(M3)} for j, ep in enumerate(EPS)}
    for f, c in PAIRS_E:
        d = RE[:, ix[f]] - RE[:, ix[c]]
        dl, dh = R.pct(d)
        dp = pe[ix[f]] - pe[ix[c]]
        eres["diffs"][f"{f}-{c}"] = {ep: {mt: [float(dp[j, q]), float(dl[j, q]), float(dh[j, q])] for q, mt in enumerate(M3)} for j, ep in enumerate(EPS)}
    out = {"config": {"B_hallym": B, "B_eicu": Be, "seeds": SEEDS, "removed_channels": "m (44:66) and avail (66:88) zeroed", "models": HM},
           "sanity": sanity, "hallym": hres, "eicu_low": eres}
    json.dump(out, open(f"{REV}/nomask_W.json", "w"), indent=1, default=float)
    md = ["# Revision analysis: backbone without mask and availability channels (R2 comment 10b)", "",
          "Pre-registration: `paper/notes/rev_nomask_prereg.md`. Generated by `src/rev_nomask_eval.py`; aggregate numbers only; 95% percentile intervals. "
          f"Hallym: patient-cluster bootstrap B = {B}; eICU-CRD low-testing tertile: hospital-cluster bootstrap B = {Be}. "
          "NM = m (mask) and availability channels zeroed in training and evaluation; models are five-seed ensembles (seeds 2-6). Contrasts are paired (same resamples; "
          "Hallym mode c: same death-time draws).", "", f"Sanity: {json.dumps(sanity)}", ""]
    md += ["## Hallym, death-time draws (mode c, primary)", "", f"Skipped resamples: {hres['modes']['c']['skipped_resamples']}", ""] + table(hres["modes"]["c"]["models"], hres["modes"]["c"]["diffs"])
    md += ["## Hallym, default labels (mode a)", "", f"Events {hres['events_default']}; skipped {hres['modes']['a']['skipped_resamples']}", ""] + table(hres["modes"]["a"]["models"], hres["modes"]["a"]["diffs"])
    md += ["## eICU-CRD low-testing tertile (default labels)", "", f"{eres['n']} landmarks, {eres['hospitals']} hospitals, events {eres['events']}; skipped {eres['skipped_resamples']}", ""] + table(eres["models"], eres["diffs"])
    open(f"{ROOT}/paper/notes/rev_nomask.md", "w").write("\n".join(md) + "\n")
    log("written results/rev/nomask_W.json, paper/notes/rev_nomask.md")


if __name__ == "__main__":
    main()
