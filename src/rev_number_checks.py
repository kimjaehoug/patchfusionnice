"""Revision analysis 3: number checks (aggregates only; no per-row output). Writes results/rev/number_checks.json.
 a. unrounded deployable-threshold alert rates (Hallym, low-testing eICU-CRD) and their difference
 b. Table 3 LightGBM Hallym 24-h AUPRC difference with patient-cluster CI (recomputed from saved predictions)
 c. Table 4 vs Table S2 low-testing eICU three-scale(target only) - rate-level 24-h AUPRC interval
 d. Hallym in-hospital death counts and the vital-sign-record rule (read-only replica of extract_hallym.py logic)
"""
import os
import sys
import json
import time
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
t0 = time.time()
out = {}


def dev_oof(tag):
    o = np.nanmean([np.load(f"{ROOT}/results/preds/{tag}_s{s}.npz")["oof"] for s in S5], 0)[:, 0]
    return o[~np.isnan(o)]


def ens_ext(tag):
    return np.mean([np.load(f"{ROOT}/results/preds/{tag}_s{s}.npz")["ext"] for s in S5], 0)


h = T.load("hallym_dyn")
e = T.load("eicu_dyn")
low = low_tertile(e)
P = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
print(f"loaded {time.time() - t0:.0f}s", flush=True)

# ------------------------------------------------------------------------------------------------------------- 3a
res = {}
util = json.load(open(f"{ROOT}/results/utility_W.json"))
for tgt, (tb, tp_) in (("hallym", ("W_base", "W_propH")), ("eicu_low", ("W_base", "W_propE"))):
    if tgt == "hallym":
        pb, pp, y, cl = P[tb][:, 0], P[tp_][:, 0], h["y24"], h["subject_id"]
    else:
        pb, pp, y, cl = ens_ext(tb)[low, 0], ens_ext(tp_)[low, 0], e["y24"][low], e["site"][low]
    ob, op = dev_oof(tb), dev_oof(tp_)
    thb, thp = float(np.quantile(ob, 0.9)), float(np.quantile(op, 0.9))
    ab, ap = pb >= thb, pp >= thp
    idx = list(boot_idx(cl, 1000, np.random.RandomState(0)))
    d = np.array([ap[i].mean() - ab[i].mean() for i in idx])
    r = {"n_rows": int(len(pb)), "n_dev_oof": [int(len(ob)), int(len(op))], "threshold": {"backbone": thb, "three_scale": thp},
         "alert_rate_backbone_pct": 100 * float(ab.mean()), "alert_rate_three_pct": 100 * float(ap.mean()),
         "diff_pct_points_unrounded": 100 * float(ap.mean() - ab.mean()),
         "diff_ci95_pct_points": [100 * float(x) for x in np.percentile(d, [2.5, 97.5])],
         "diff_from_rounded_rates_1dp": round(100 * float(ap.mean()), 1) - round(100 * float(ab.mean()), 1),
         "n_alerts": [int(ab.sum()), int(ap.sum())]}
    uu = util["H" if tgt == "hallym" else "E"]["models"]
    r["utility_W_json_alert_rate_pct"] = {"backbone": 100 * uu["backbone"]["deployable"]["0.1"]["alert_rate"],
                                          "proposed": 100 * uu["proposed"]["deployable"]["0.1"]["alert_rate"]}
    r["utility_W_json_diff_ci"] = [100 * x for x in util["H" if tgt == "hallym" else "E"]["diff_proposed_minus_backbone"]["deployable10_alert_rate"]]
    res[tgt] = r
    print(f"[3a {tgt}] backbone {r['alert_rate_backbone_pct']:.3f}%  three-scale {r['alert_rate_three_pct']:.3f}%  diff {r['diff_pct_points_unrounded']:.3f} "
          f"[{r['diff_ci95_pct_points'][0]:.2f},{r['diff_ci95_pct_points'][1]:.2f}]  diff of rounded 1-dp rates {r['diff_from_rounded_rates_1dp']:.1f}", flush=True)
out["3a_alert_rates"] = res

# ------------------------------------------------------------------------------------------------------------- 3b
LG = {"lgbm_src": "F_lgbm", "lgbm_rate": "L_rateH", "lgbm_three": "L_threeH"}
PL = {g: np.mean([np.load(f"{ROOT}/results/preds/{tag}_s{s}.npz")["hal"] for s in (2, 3, 4)], 0) for g, tag in LG.items()}
y = h["y24"]
idx = [i for i in boot_idx(h["subject_id"], 1000, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
saved = json.load(open(f"{ROOT}/results/lgbm_reobs_W.json"))["H"]["y24"]
r = {"seeds": [2, 3, 4], "bootstrap": "1000 patient-cluster resamples, RandomState(0) (as lgbm_reobs_eval.py)", "events": int(y.sum()), "rows": int(len(y)),
     "auprc": {g: AP(y, PL[g][:, 0]) for g in PL}, "auroc": {g: A(y, PL[g][:, 0]) for g in PL}}
for a_ in ("lgbm_three", "lgbm_rate"):
    for mn, f in (("auprc", AP), ("auroc", A)):
        bs = boot_metric(f, y, PL[a_][:, 0], idx) - boot_metric(f, y, PL["lgbm_src"][:, 0], idx)
        r[f"{a_}-lgbm_src_{mn}"] = [f(y, PL[a_][:, 0]) - f(y, PL["lgbm_src"][:, 0]), *np.percentile(bs, [2.5, 97.5]).tolist()]
        r[f"{a_}-lgbm_src_{mn}_saved_json"] = saved[f"{a_}-lgbm_src_{mn}"]
r["table3_printed"] = "AUROC +0.024 (-0.014 to +0.062); AUPRC printed as '0.187 to 0.208' (point values only)"
out["3b_lgbm_hallym"] = r
print("[3b]", {k: [round(x, 4) for x in v] for k, v in r.items() if k.endswith("lgbm_src_auprc") or k.endswith("lgbm_src_auroc")}, flush=True)

# ------------------------------------------------------------------------------------------------------------- 3c
site_raw = e["site"]
site_str = np.asarray(e["site"]).astype(str)
Pt, Pr = ens_ext("W_propTE"), ens_ext("W_thinE")
yE = e["y24"]
ss = np.array([s for s in np.unique(site_str[low]) if (low & (site_str == s)).sum() >= 500])
m500 = low & np.isin(site_str, ss)
res = {"site_dtype": str(np.asarray(site_raw).dtype), "seeds": list(S5),
       "table4_source": "results/fidelity_rule_W.json['low']['y24']['three-rate_auprc'] (src/fidelity_rule.py): hospitals with >=500 low-tertile windows, site cast to str",
       "tableS2_source": "results/tfrac5_W.json['E_y24']['target_only-thinning_auprc'] (src/tfrac5_eval.py): all low-testing rows, raw site dtype",
       "saved_json": {"fidelity_rule": json.load(open(f"{ROOT}/results/fidelity_rule_W.json"))["low"]["y24"]["three-rate_auprc"],
                      "tfrac5": json.load(open(f"{ROOT}/results/tfrac5_W.json"))["E_y24"]["target_only-thinning_auprc"]},
       "population": {"low_all": {"rows": int(low.sum()), "hospitals": int(len(np.unique(site_str[low]))), "events": int(yE[low].sum())},
                      "low_ge500": {"rows": int(m500.sum()), "hospitals": int(len(ss)), "events": int(yE[m500].sum())}}, "runs": {}}


def run(mask, cl, B, seed):
    yy, a, b = yE[mask], Pt[mask, 0], Pr[mask, 0]
    ii = [i for i in boot_idx(cl, B, np.random.RandomState(seed)) if 0 < yy[i].sum() < len(i)]
    bs = boot_metric(AP, yy, a, ii) - boot_metric(AP, yy, b, ii)
    return [float(AP(yy, a) - AP(yy, b)), *np.percentile(bs, [2.5, 97.5]).tolist()], len(ii)


for name, mask in (("low_all", low), ("low_ge500", m500)):
    for lab, site in (("site_raw_dtype", site_raw), ("site_str", site_str)):
        for seed in range(6):
            v, nres = run(mask, site[mask], 1000, seed)
            res["runs"][f"{name}|{lab}|B1000|seed{seed}"] = v + [nres]
        v, nres = run(mask, site[mask], 5000, 0)
        res["runs"][f"{name}|{lab}|B5000|seed0"] = v + [nres]
    print(f"[3c {name}]", {k: [round(x, 4) for x in v[:3]] for k, v in res["runs"].items() if k.startswith(name) and "B1000|seed0" in k},
          flush=True)
out["3c_table4_vs_S2"] = res

# ------------------------------------------------------------------------------------------------------------- 3d
os.environ["PF_HOURS"] = "72"
os.environ["PF_ROOT"] = ROOT
src = open(f"{ROOT}/src/extract_hallym.py").read()
ns = {"__file__": f"{ROOT}/src/extract_hallym.py"}
exec(src[:src.index("cohorts, longs, funnel")], ns)                # ts, rd, onset, icu_end, SITES (read-only helpers)
ts_, rd_, onset_ = ns["ts"], ns["rd"], ns["onset"]
rows = []
for s in ns["SITES"]:
    adm = rd_(s, "admission"); pi = rd_(s, "patient_info").drop_duplicates("hadm_id"); dsc = rd_(s, "discharge").drop_duplicates("hadm_id"); vs = rd_(s, "vital_signs")
    vs["t"] = ts_(vs["charttime"])
    VCOL = ["admission_sbp", "admission_dbp", "admission_bt", "admission_hr", "admission_rr", "admission_spo2"]
    for col in VCOL:
        vs[col] = pd.to_numeric(vs[col], errors="coerce").replace(0, np.nan)
    vs = vs[vs[VCOL].notna().any(axis=1)]
    icu = adm.loc[adm["icu_admission_ever"].astype(str).str.strip() == "Y", "hadm_id"].unique()
    vs = vs[vs["hadm_id"].isin(icu)].dropna(subset=["t"])
    r_ = []
    for hid, g in vs.groupby("hadm_id"):
        hrs = np.unique(g["t"].values.astype("datetime64[h]"))
        r_.append((hid, onset_(hrs), g["t"].max()))
    c = pd.DataFrame(r_, columns=["hadm_id", "t0", "t_last"])
    c = c.merge(pi[["hadm_id", "subject_id", "age"]], on="hadm_id", how="left").merge(dsc[["hadm_id", "death_flag", "death_date", "discharge_date"]], on="hadm_id", how="left")
    c = c[c.t0.notna() & c.age.between(18, 80)].sort_values(["subject_id", "t0"]).drop_duplicates("subject_id")
    dd = pd.to_datetime(c.death_date, errors="coerce"); disd = pd.to_datetime(c.discharge_date, errors="coerce")
    inh = (c.death_flag.astype(str).str.strip() == "Y") & dd.notna() & (dd <= disd + pd.Timedelta(days=1))
    lastd = c.t_last.dt.normalize()
    c["inh"] = inh
    c["cat"] = np.where(lastd == dd, "on_death_date", np.where(lastd == dd - pd.Timedelta(days=1), "day_before", "neither_noon_rule"))
    c["noon_exact"] = (c.t_last - lastd) == pd.Timedelta(hours=12)
    c["after"] = lastd > dd
    c["stay_id"] = s + "_" + c.hadm_id
    rows.append(c[["stay_id", "inh", "cat", "noon_exact", "after"]])
R = pd.concat(rows)
an = set(np.asarray(h["stay_id"]).astype(str))
coh = pd.read_parquet(f"{ROOT}/data/hallym_cohort72.parquet")
R["cohort72"] = R.stay_id.isin(set(coh.stay_id[coh.t_death_h.notna()]))
R["analysed"] = R.stay_id.isin(an)
D = R[R.inh]
tab = {}
for nm, sub in (("A_all_first_eligible_inhospital_deaths_before_hour12_filter", D), ("B_cohort72_deaths_(alive_and_monitored_at_h12)", D[D.cohort72]),
                ("C_analysed_1102_stays", D[D.analysed])):
    vc = sub.cat.value_counts().to_dict()
    tab[nm] = {"deaths": int(len(sub)), "on_death_date": int(vc.get("on_death_date", 0)), "day_before": int(vc.get("day_before", 0)),
               "neither_noon_rule": int(vc.get("neither_noon_rule", 0)), "last_record_exactly_12:00_among_matched": int((sub.noon_exact & (sub.cat != "neither_noon_rule")).sum()),
               "matched_excluding_exact_12:00 (hallym_time_mi.from_last definition)": int(((sub.cat != "neither_noon_rule") & ~sub.noon_exact).sum()),
               "last_record_after_death_date": int(sub.after.sum())}
out["3d_death_counts"] = {"analysed_stays": int(len(an)), "table": tab,
                          "hallym_time_mi_json": json.load(open(f"{ROOT}/results/hallym_time_mi_W.json"))["info"] if "info" in json.load(open(f"{ROOT}/results/hallym_time_mi_W.json")) else None}
print("[3d]", json.dumps(tab, indent=1), flush=True)
out["runtime_s"] = time.time() - t0
json.dump(out, open(f"{OUT}/number_checks.json", "w"), indent=1, default=float)
print(f"written; runtime {time.time() - t0:.0f}s")
