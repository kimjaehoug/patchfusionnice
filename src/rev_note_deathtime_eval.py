"""H4: documented death clock times (discharge-note extraction, src/hallym_note_deathtime.py) against the death-time construction, Hallym only.
(a) consistency of t_note with the default rule and the draw intervals; (b) label changes; (c) hybrid analysis (documented stays use t_note,
other dead stays use uniform draws; modes c/d as in rev_main_eval, B = 2000, RS(101)/(102)/(103)); (d) documented vs undocumented dead stays.
Aggregates only. Writes results/rev/note_deathtime_W.json and paper/notes/rev_note_deathtime.md."""
import os
os.environ.setdefault("REV_NPROC", "30")
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_deathtime_defense as D
import rev_main_eval as R
import train as T
from eval_hallym import boot_idx

ROOT, REV, SEEDS = R.ROOT, R.REV, R.SEEDS
B = 2000
T0 = time.time()
LOGF = open(f"{REV}/note_deathtime.log", "a")


def log(*a):
    s = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


def q(x, ps=(5, 25, 50, 75, 95)):
    return {str(p): float(np.percentile(x, p)) for p in ps} if len(x) else {}


def main():
    h = T.load("hallym_dyn")
    HS = dict(np.load(f"{REV}/hallym_seed_preds.npz"))
    n = len(h["y24"]); NAMES, TAG, PAIRS = D.NAMES_H, D.TAG_H, D.PAIRS_H; M = len(NAMES)
    coh, lo_p, lo_f, hi_h, info = D.hallym_intervals(h)
    sid = h["stay_id"].astype(str); L = np.asarray(h["landmark"], float); dead = np.asarray(h["yhosp"] == 1)
    pos_ok = pd.Index(lo_p.index).get_indexer(sid); pk = np.maximum(pos_ok, 0)
    miss = dead & (pos_ok < 0)
    td_def = np.where(dead, L + np.asarray(h["t_event"], float), np.nan)
    maxL = pd.Series(L).groupby(sid).max().reindex(lo_p.index).values

    nt = pd.read_parquet(f"{ROOT}/data/derived/hallym_note_deathtime.parquet")
    nt = nt[nt.stay_id.isin(lo_p.index)].drop_duplicates("stay_id").set_index("stay_id")
    t0 = coh["t0"].reindex(nt.index)
    nt["tn_h"] = (nt["t_note"] - t0).dt.total_seconds() / 3600
    tn = nt["tn_h"].reindex(lo_p.index).values                   # NaN = undocumented
    docs = ~np.isnan(tn)
    mism = (nt["has_date"] & ~nt["date_match"]).reindex(lo_p.index).fillna(False).values.astype(bool)
    default_h = coh["t_death_h"].reindex(lo_p.index).values       # default rule: t0 + t_death_h
    lo_pv, lo_fv, hi_v = lo_p.values, lo_f.values, hi_h.values
    hosp = coh["hospital"].reindex(lo_p.index).values
    out = {"info": info, "n_dead_stays_with_interval": int(len(lo_p)), "n_documented_stays": int(docs.sum()),
           "n_documented_date_mismatch": int((docs & mism).sum())}

    # (a) consistency
    a = {"per_hospital": {s: {"dead_stays": int((hosp == s).sum()), "documented_stays": int((docs & (hosp == s)).sum()),
                              "documented_rows": int(np.isin(sid, lo_p.index[docs & (hosp == s)]).sum())} for s in sorted(set(hosp))}}
    tnd, dd = tn[docs], default_h[docs]
    diff = tnd - dd
    a["t_note_before_last_landmark"] = int((tnd < maxL[docs]).sum())
    a["t_note_before_default_rule_time"] = int((tnd < dd).sum())
    a["diff_t_note_minus_default_h"] = {"median": float(np.median(diff)), "q25": float(np.percentile(diff, 25)), "q75": float(np.percentile(diff, 75)),
                                       "share_abs_le_1h": float((np.abs(diff) <= 1).mean()), "share_abs_le_3h": float((np.abs(diff) <= 3).mean())}
    for nm, lo_v in (("primary", lo_pv), ("vitalfree", lo_fv)):
        l_, h_ = lo_v[docs], hi_v[docs]
        inside = (tnd >= l_) & (tnd < h_)
        u = (tnd - l_) / (h_ - l_)
        ks = stats.kstest(u, "uniform")
        ui = u[inside]
        a[nm] = {"share_inside_interval": float(inside.mean()), "n_inside": int(inside.sum()), "interval_width_median_h": float(np.median(h_ - l_)),
                 "u_quantiles_all": q(u), "ks_stat_all": float(ks.statistic), "ks_p_all": float(ks.pvalue),
                 "u_below_0": int((u < 0).sum()), "u_ge_1": int((u >= 1).sum()),
                 "ks_stat_inside_only": float(stats.kstest(ui, "uniform").statistic) if len(ui) > 1 else None,
                 "ks_p_inside_only": float(stats.kstest(ui, "uniform").pvalue) if len(ui) > 1 else None}
    a["t_note_hour_of_day_quantiles"] = q((nt["t_note"].dt.hour + nt["t_note"].dt.minute / 60).values)
    out["a"] = a
    log("a", json.dumps(a)[:400])

    # (b) labels
    labels = lambda td: np.stack([np.where(np.isnan(td), 0, ((td > L) & (td <= L + w)).astype(int)) for w in (24, 48)])
    Ydef = labels(td_def)
    tn_row = np.where(pos_ok >= 0, tn[pk], np.nan)
    drow = ~np.isnan(tn_row)
    Ynote = labels(np.where(drow, tn_row, td_def))
    ch = (Ynote != Ydef)[:, drow].sum(1)
    U = np.random.RandomState(102).rand(B, len(lo_pv))
    def draw(lo_a, b):
        td = np.where(pos_ok >= 0, lo_a[pk] + U[b][pk] * (hi_v - lo_a)[pk], np.nan)
        return np.where(miss, td_def, td)
    exp = {}
    for nm, lo_a in (("primary", lo_pv), ("vitalfree", lo_fv)):
        shs = np.array([(labels(draw(lo_a, b)) != Ydef)[:, drow].mean(1) for b in range(B)])
        exp[nm] = {"mean_share_changed_24h_48h": shs.mean(0).tolist(), "mean_rows_changed_24h_48h": (shs.mean(0) * drow.sum()).tolist()}
    out["b"] = {"documented_rows": int(drow.sum()), "rows_changed_t_note_vs_default_24h_48h": ch.tolist(),
                "share_changed_t_note_vs_default_24h_48h": (ch / drow.sum()).tolist(),
                "default_events_documented_rows_24h_48h": Ydef[:, drow].sum(1).tolist(), "t_note_events_documented_rows_24h_48h": Ynote[:, drow].sum(1).tolist(),
                "rows_documented_with_t_note_not_after_landmark": int((drow & (tn_row <= L)).sum()), "expected_under_draws": exp}
    log("b", json.dumps(out["b"]))

    # (c) hybrid
    P_ens = np.stack([HS[TAG[k]].mean(0) for k in NAMES]); P_seed = np.stack([HS[TAG[k]] for k in NAMES])
    idxs = list(boot_idx(h["subject_id"], B, np.random.RandomState(101)))
    SP = np.random.RandomState(103).randint(0, len(SEEDS), (B, M, len(SEEDS)))
    seedmix = lambda b: np.stack([P_seed[m, SP[b, m]].mean(0) for m in range(M)])
    plaus = docs & (tn >= maxL)
    variants = {"hybrid_primary": (lo_pv, docs), "hybrid_vitalfree": (lo_fv, docs),
                "hybrid_primary_excl_date_mismatch": (lo_pv, docs & ~mism), "hybrid_primary_plausible_only": (lo_pv, plaus)}
    out["c"] = {}
    for nm, (lo_a, use) in variants.items():
        tnu = np.where(use, tn, np.nan)
        tn_r = np.where(pos_ok >= 0, tnu[pk], np.nan)
        def hy(b):
            td = draw(lo_a, b)
            return np.where(np.isnan(tn_r), td, tn_r)
        def w(b):
            Yd = labels(hy(b)); ii = idxs[b]; Ps = seedmix(b)
            return D.evm(Yd, P_ens, ii), D.evm(Yd, Ps, ii), D.evm(Yd, P_ens, None), D.evm(Yd, Ps, None), Yd.sum(1)
        Rr = R.pmap(w, B)
        evs = np.median(np.stack([r[4] for r in Rr]), 0)
        for m, md in ((0, "c"), (1, "d")):
            res = D.summarize(np.stack([r[m] for r in Rr]), None, NAMES, PAIRS, ptd=np.stack([r[m + 2] for r in Rr]))
            res["events_median_24h_48h"] = evs.tolist(); res["documented_stays_used"] = int(use.sum())
            out["c"][f"{nm}_{md}"] = res
        log("c", nm, "done")

    # (d) documented vs undocumented dead stays
    y24 = np.asarray(h["y24"]).astype(int); y48 = np.asarray(h["y48"]).astype(int)
    dd_ = {}
    age = coh["age"].reindex(lo_p.index).values
    for nm, mk in (("documented", docs), ("undocumented", ~docs)):
        st = lo_p.index[mk]
        rr = np.isin(sid, st)
        dd_[nm] = {"stays": int(mk.sum()), "rows": int(rr.sum()), "rows_per_stay": float(rr.sum() / max(mk.sum(), 1)),
                   "by_hospital": {s: int((mk & (hosp == s)).sum()) for s in sorted(set(hosp))},
                   "default_y24_pos_rows": int(y24[rr].sum()), "default_y48_pos_rows": int(y48[rr].sum()),
                   "stays_with_y24_pos_row": int(len(np.unique(sid[rr & (y24 == 1)]))),
                   "share_rows_y24_pos": float(y24[rr].mean()), "median_death_time_from_t0_h": float(np.median(default_h[mk])),
                   "median_age": float(np.median(age[mk])), "median_last_landmark_h": float(np.median(maxL[mk]))}
    out["d"] = dd_
    json.dump(out, open(f"{REV}/note_deathtime_W.json", "w"), indent=1, default=float)
    write_md(out)
    log("written")


def write_md(o):
    L = ["# H4: documented death times from discharge notes vs the death-time construction (Hallym)", "",
         "Counts and aggregate statistics only. t_note = death date + clock time extracted from the discharge note (`src/hallym_note_deathtime.py`). "
         f"Dead stays with an interval: {o['n_dead_stays_with_interval']}; documented: {o['n_documented_stays']} (date mismatch: {o['n_documented_date_mismatch']}).", "",
         "## (a) Consistency", "", "| hospital | dead stays | documented stays | documented rows |", "|---|---|---|---|"]
    for s, v in o["a"]["per_hospital"].items():
        L.append(f"| {s} | {v['dead_stays']} | {v['documented_stays']} | {v['documented_rows']} |")
    a = o["a"]; d = a["diff_t_note_minus_default_h"]
    L += ["", f"t_note before last landmark: {a['t_note_before_last_landmark']}; before default-rule time (t0 + t_death_h): {a['t_note_before_default_rule_time']}. "
          f"t_note - default (h): median {d['median']:.2f}, IQR [{d['q25']:.2f}, {d['q75']:.2f}], share |diff|<=1 h {d['share_abs_le_1h']:.3f}, <=3 h {d['share_abs_le_3h']:.3f}.", "",
          "| interval | inside [lo,hi) | median width h | u quantiles 5/25/50/75/95 (all) | u<0 | u>=1 | KS D (p), all | KS D (p), inside only |", "|---|---|---|---|---|---|---|---|"]
    for k in ("primary", "vitalfree"):
        v = a[k]; uq = v["u_quantiles_all"]
        L.append(f"| {k} | {v['n_inside']} ({v['share_inside_interval']:.3f}) | {v['interval_width_median_h']:.1f} | " + "/".join(f"{uq[p]:.2f}" for p in ("5", "25", "50", "75", "95"))
                 + f" | {v['u_below_0']} | {v['u_ge_1']} | {v['ks_stat_all']:.3f} ({v['ks_p_all']:.3g}) | "
                 + (f"{v['ks_stat_inside_only']:.3f} ({v['ks_p_inside_only']:.3g})" if v["ks_stat_inside_only"] is not None else "NA") + " |")
    b = o["b"]
    L += ["", "## (b) Labels on rows of documented stays", "", f"Rows {b['documented_rows']}; default events 24h/48h {b['default_events_documented_rows_24h_48h']}; under t_note {b['t_note_events_documented_rows_24h_48h']}; "
          f"rows with t_note not after landmark: {b['rows_documented_with_t_note_not_after_landmark']}.", "",
          f"Rows changed (t_note vs default) 24h/48h: {b['rows_changed_t_note_vs_default_24h_48h']} (share {[round(x, 3) for x in b['share_changed_t_note_vs_default_24h_48h']]}).", ""]
    for k, v in b["expected_under_draws"].items():
        L.append(f"Expected under {k} draws (mean of 2000): share changed {[round(x, 3) for x in v['mean_share_changed_24h_48h']]}, rows {[round(x, 1) for x in v['mean_rows_changed_24h_48h']]}.")
    L += ["", "## (c) Hybrid analysis (AUROC / AUPRC, 95% CI)", ""]
    for k, r in o["c"].items():
        L += [f"### {k}", "", f"Documented stays used {r['documented_stays_used']}; median events 24h/48h {r['events_median_24h_48h']}; skipped {r['skipped_resamples']}", ""] + D.tab(r) + [""]
    L += ["## (d) Documented vs undocumented dead stays", "", "| group | stays | rows | rows/stay | y24+ rows | y48+ rows | stays with y24+ | share y24+ rows | median death time h | median age | by hospital |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in o["d"].items():
        L.append(f"| {k} | {v['stays']} | {v['rows']} | {v['rows_per_stay']:.1f} | {v['default_y24_pos_rows']} | {v['default_y48_pos_rows']} | {v['stays_with_y24_pos_row']} | "
                 f"{v['share_rows_y24_pos']:.3f} | {v['median_death_time_from_t0_h']:.0f} | {v['median_age']:.0f} | {v['by_hospital']} |")
    open(f"{ROOT}/paper/notes/rev_note_deathtime.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
