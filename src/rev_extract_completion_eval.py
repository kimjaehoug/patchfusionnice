"""A3/A4: frozen-model evaluation on the original vs the note-completed Hallym feed (paper/notes/rev_extract_completion_prereg.md).
Models at the original feed: backbone W_base, generic W_gen, rate W_thinH, three W_propH (cached predictions of rev_main_eval).
Same models at the completed feed (data/hallym_cmp_dyn_tensor.npz, full-MIMIC standardisation) + W_thinC / W_propC (if present).
Labels: primary = death-time draws (mode c of rev_main_eval: ensemble fixed, boot RS(101), draws RS(102), B = 2000, point = median over resamples
of the full-data metric); calendar-day outcomes cal1/cal2 (rev_deathtime_defense H1, boot RS(101)). AUROC / AUPRC at 24 h / 48 h.
Paired: completed - original per model; contrasts on each feed with the same resamples. Aggregates only -> results/rev/extract_completion_W.json."""
import os
os.environ.setdefault("REV_NPROC", "30")
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as AU, average_precision_score as AP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_main_eval as R
import train as T
from eval_hallym import frozen_preds, boot_idx

ROOT, REV, SEEDS = R.ROOT, R.REV, R.SEEDS
B = 2000
T0 = time.time()
HZ, MT = ["24h", "48h"], ["auroc", "auprc"]
TAGS = {"base": "W_base", "gen": "W_gen", "rate": "W_thinH", "three": "W_propH", "rateC": "W_thinC", "threeC": "W_propC"}
CACHE = f"{REV}/extract_completion_seed_preds.npz"


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def get_preds(hc):
    HS = dict(np.load(f"{REV}/hallym_seed_preds.npz"))          # original feed (cached by rev_main_eval)
    C = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
    st = None
    for k, tag in TAGS.items():
        if tag in C:
            continue
        if not all(os.path.exists(f"{ROOT}/results/preds/{tag}_s{s}.pt") for s in SEEDS):
            log("missing frozen models, skipped:", tag)
            continue
        if st is None:
            d = T.load("mimic_dyn"); st = T.fit_stats(d["x"]); del d
        C[tag] = np.stack([frozen_preds(f"{tag}_s{s}", hc, st, "cpu") for s in SEEDS]).astype(np.float32)
        log("frozen preds on completed feed", tag, C[tag].shape)
        np.savez(CACHE, **C)
    P = {}
    for k, tag in TAGS.items():
        if tag in HS:
            P[f"{k}@orig"] = HS[tag].mean(0)
        if tag in C:
            P[f"{k}@cmp"] = C[tag].mean(0)
    return P


def evm(Y, P, idx):
    """Y (2, n); P (M, n, 4) -> (M, 2, 2) AUROC/AUPRC of the y24 / y48 prediction column."""
    out = np.full((P.shape[0], 2, 2), np.nan)
    for j in range(2):
        y = Y[j] if idx is None else Y[j][idx]
        if y.min() == y.max():
            continue
        for m in range(P.shape[0]):
            p = P[m, :, j] if idx is None else P[m, idx, j]
            out[m, j] = (AU(y, p), AP(y, p))
    return out


def pairs_of(names):
    have = lambda k: k in names
    E1 = [(f"{k}@cmp", f"{k}@orig") for k in ("base", "gen", "rate", "three", "rateC", "threeC") if have(f"{k}@cmp") and have(f"{k}@orig")]
    E1 += [(f"{f}C@cmp", f"{f}@orig") for f in ("rate", "three") if have(f"{f}C@cmp")]            # retrained-on-completed vs published headline
    base = [("rate", "base"), ("three", "base"), ("three", "rate"), ("rate", "gen"), ("three", "gen"), ("gen", "base")]
    E2 = [(f"{a}@cmp", f"{b}@cmp") for a, b in base]
    E2 += [(f"{a}@orig", f"{b}@orig") for a, b in base]
    extra = [("rateC", "base"), ("threeC", "base"), ("threeC", "rateC"), ("rateC", "rate"), ("threeC", "three"), ("rateC", "gen"), ("threeC", "gen")]
    E2 += [(f"{a}@cmp", f"{b}@cmp") for a, b in extra]
    E1 = [p for p in E1 if p[0] in names and p[1] in names]
    E2 = [p for p in E2 if p[0] in names and p[1] in names]
    return E1 + E2, len(E1)


def main():
    h = T.load("hallym_dyn")
    hc = T.load("hallym_cmp_dyn")
    same = {k: bool(np.array_equal(h[k], hc[k])) for k in ("stay_id", "subject_id", "landmark", "t_event", "event", "y24", "y48", "y168", "yhosp")}
    assert all(same.values()), same
    log("cohort / labels identical:", same)
    P = get_preds(hc)
    names = list(P)
    log("models:", names)
    M = len(names)
    Pst = np.stack([P[k] for k in names])
    lo_h, hi_h, dinfo = R.death_time_construction(h)
    n = len(h["y24"]); L = h["landmark"].astype(float); sid = h["stay_id"].astype(str)
    pos_ok = pd.Index(lo_h.index).get_indexer(sid)
    lo_a, hi_a = lo_h.values, hi_h.values
    td_def = np.where(h["yhosp"] == 1, L + h["t_event"], np.nan)
    miss = (h["yhosp"] == 1) & (pos_ok < 0)
    pk = np.maximum(pos_ok, 0)
    U = np.random.RandomState(102).rand(B, len(lo_a))
    idxs = list(boot_idx(h["subject_id"], B, np.random.RandomState(101)))

    def draw_td(b):
        td = np.where(pos_ok >= 0, lo_a[pk] + U[b][pk] * (hi_a - lo_a)[pk], np.nan)
        return np.where(miss, td_def, td)

    def labels(td):
        return np.stack([np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int)) for w in (24, 48)])
    chk = (labels(td_def) != np.stack([h["y24"], h["y48"]])).sum(1)
    log("default-label reconstruction mismatches", chk.tolist())

    def w_draw(b):
        Yd = labels(draw_td(b))
        return evm(Yd, Pst, idxs[b]), evm(Yd, Pst, None)
    log("primary death-time draws, B =", B)
    Rd = R.pmap(w_draw, B)
    # calendar-day outcomes (rev_deathtime_defense H1)
    coh = pd.read_parquet(f"{ROOT}/data/hallym_cohort72.parquet").set_index("stay_id")
    dd = {}
    for s in coh["hospital"].unique():
        d = pd.read_csv(f"{ROOT}/data/hallym_raw/{s}/discharge.csv", low_memory=False, usecols=["hadm_id", "death_date"])
        d["stay_id"] = s + "_" + d["hadm_id"].astype(str)
        dd.update(dict(zip(d["stay_id"], pd.to_datetime(d["death_date"], errors="coerce"))))
    coh["death_date"] = coh.index.map(dd)
    dead = np.asarray(h["yhosp"] == 1)
    dL = (pd.to_datetime(pd.Series(coh["t0"].reindex(sid).values)) + pd.to_timedelta(L, unit="h")).dt.normalize()
    dday = ((pd.to_datetime(pd.Series(coh["death_date"].reindex(sid).values)) - dL).dt.days).values.astype(float)
    keep = ~(dead & ((dday < 0) | np.isnan(dday)))
    Yc = np.stack([(dead & np.isin(dday, (0, 1))).astype(int), (dead & np.isin(dday, (0, 1, 2))).astype(int)])
    kidx = np.where(keep)[0]

    def w_cal(b):
        ii = idxs[b]; ii = ii[keep[ii]]
        return evm(Yc, Pst, ii)
    log("calendar-day outcomes")
    Rc = R.pmap(w_cal, B)

    pairs, n_e1 = pairs_of(names)
    ix = {k: i for i, k in enumerate(names)}
    pct = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0)

    def pack(pt, lo, hi):
        return {HZ[j]: {MT[q]: [float(pt[j, q]), float(lo[j, q]), float(hi[j, q])] for q in range(2)} for j in range(2)}

    def summarize(arr, pt_fn):
        """arr (B, M, 2, 2) bootstrap metrics; pt_fn(i, j) -> point estimate (2, 2) of model i (or difference i - j)."""
        res = {"skipped_resamples": {HZ[j]: int(np.isnan(arr[:, 0, j, 0]).sum()) for j in range(2)}, "models": {}, "contrasts": {}}
        lo, hi = pct(arr)
        for k in names:
            res["models"][k] = pack(pt_fn(ix[k], None), lo[ix[k]], hi[ix[k]])
        for f, c in pairs:
            d = arr[:, ix[f]] - arr[:, ix[c]]
            dl, dh = pct(d)
            res["contrasts"][f"{f} - {c}"] = pack(pt_fn(ix[f], ix[c]), dl, dh)
        return res
    out = {"config": {"B": B, "boot_seed": 101, "draw_seed": 102, "n_rows": int(n), "n_stays": int(len(np.unique(sid))), "models": names,
                      "tags": TAGS, "n_E1_contrasts": n_e1, "default_label_mismatches": chk.tolist(), "death_time": dinfo,
                      "events_default": {"y24": int(h["y24"].sum()), "y48": int(h["y48"].sum())},
                      "events_calendar_rows": {"cal1": int(Yc[0][keep].sum()), "cal2": int(Yc[1][keep].sum())}, "rows_calendar_used": int(keep.sum()),
                      "cohort_identical": same}}
    full = np.stack([r[1] for r in Rd])                                            # (B, M, 2, 2) full-data metric under draw b
    ptd = lambda i, j: np.nanmedian(full[:, i] if j is None else full[:, i] - full[:, j], 0)
    out["primary_draws"] = summarize(np.stack([r[0] for r in Rd]), ptd)
    ptc_all = evm(Yc, Pst, kidx)
    ptc = lambda i, j: ptc_all[i] if j is None else ptc_all[i] - ptc_all[j]
    out["calendar"] = summarize(np.stack(Rc), ptc)
    # point-estimate view of the primary mode without draws is not reported (default labels differ by construction)
    json.dump(out, open(f"{ROOT}/results/rev/extract_completion_W.json", "w"), indent=1)
    log("written results/rev/extract_completion_W.json")


if __name__ == "__main__":
    main()
