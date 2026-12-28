"""Revision checks on eICU-CRD (aggregates only; no stay/patient identifiers or per-row data are printed or saved).

 1. discharge-weight fallback in the norepinephrine mcg/min -> mcg/kg/min conversion (leakage concern) + sensitivity
 2. treatment-limitation / comfort-care orders (carePlanGeneral 'Care Limitation', 'Ordered Protocols'='End of life',
    carePlanEOL) charted at/before the landmark + sensitivity
 3. low / mid / high testing tertiles (24h, 48h, 7d, in-hospital)

Usage (from src/): python rev_eicu_checks.py [--B 1000] [--tasks 1 2 3]
Outputs: results/rev/eicu_checks_W.json, paper/notes/rev_eicu_checks.md
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

os.environ.setdefault("BOOT_JOBS", "32")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from eval_hallym import boot_idx
from bootstrap_par import boot_metric

ROOT = T.ROOT
RAW = os.environ.get("EICU_DIR", f"{ROOT}/data/raw/eicu-collaborative-research-database-2.0")
MODELS = {"base": "W_base", "gen": "W_gen", "rw": "W_rwE", "sel": "W_selE", "thin": "W_thinE", "prop": "W_propE"}
MNAME = {"base": "backbone", "gen": "generic", "rw": "reweighting", "sel": "selection-only",
         "thin": "rate-level re-obs.", "prop": "three-scale re-obs."}
SEEDS = [2, 3, 4, 5, 6]
EPS = ["y24", "y48", "y168", "yhosp"]
EPN = {"y24": "24-h", "y48": "48-h", "y168": "7-day", "yhosp": "in-hospital"}
DIFFS = {"rate-backbone": ("thin", "base"), "three-backbone": ("prop", "base"), "three-rate": ("prop", "thin")}
t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)


def rd(n):
    return f"read_csv('{RAW}/{n}.csv.gz', header=true, quote='\"', strict_mode=false, sample_size=200000)"


# ---------------------------------------------------------------- setup
def tertile_labels(e):
    """Same construction as link_eval.low_tertile, returning low/mid/high/None per reassessment row."""
    site = e["site"]
    crit = [7, 13, 14, 16, 20, 21]
    hr = pd.Series(e["m"][:, :, crit].mean((1, 2))).groupby(site).transform("mean").values
    big = pd.Series(1, index=site).groupby(level=0).transform("size").values >= 200
    tert = np.full(len(hr), None, object)
    tert[big] = pd.qcut(pd.Series(hr[big]), 3, labels=["low", "mid", "high"]).values
    return tert, hr, big


def load_preds(n):
    out = {}
    for k, tag in MODELS.items():
        ps = [np.load(f"{ROOT}/results/preds/{tag}_s{s}.npz")["ext"] for s in SEEDS]
        out[k] = np.mean(ps, 0)
        assert out[k].shape == (n, 4), out[k].shape
    return out


def block(y_all, P, site, mask, eps, B, boot=True):
    """Metrics for six models and bootstrap differences on rows in `mask` (hospital-cluster bootstrap)."""
    res = {"n_rows": int(mask.sum()), "n_hosp": int(len(np.unique(site[mask]))), "eps": {}}
    if mask.sum() == 0:
        return res
    cl = site[mask]
    idx_all = list(boot_idx(cl, B, np.random.RandomState(0))) if boot else None
    for ep in eps:
        j = EPS.index(ep)
        y = y_all[ep][mask]
        r = {"events": int(y.sum()), "models": {}, "diffs": {}}
        if y.sum() == 0 or y.sum() == len(y):
            res["eps"][ep] = r
            continue
        S = {k: P[k][mask][:, j] for k in MODELS}
        for k in MODELS:
            r["models"][k] = {"auroc": float(A(y, S[k])), "auprc": float(AP(y, S[k])), "oe": float(y.sum() / S[k].sum())}
        if boot:
            idx = [i for i in idx_all if 0 < y[i].sum() < len(i)]
            bm = {}
            for k in ("base", "thin", "prop"):
                bm[k] = {"auroc": boot_metric(A, y, S[k], idx), "auprc": boot_metric(AP, y, S[k], idx)}
            r["n_boot_valid"] = len(idx)
            for dn, (a, b) in DIFFS.items():
                r["diffs"][dn] = {}
                for mt in ("auroc", "auprc"):
                    d = bm[a][mt] - bm[b][mt]
                    est = r["models"][a][mt] - r["models"][b][mt]
                    r["diffs"][dn][mt] = {"est": float(est), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
            del idx
        res["eps"][ep] = r
    del idx_all
    return res


# ---------------------------------------------------------------- markdown helpers
def f3(v):
    return f"{v:.3f}"


def ci(d):
    return f"{d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def md_models(res, eps, title):
    s = [f"**{title}** (rows={res['n_rows']:,}, hospitals={res['n_hosp']})\n"]
    if not res["eps"]:
        return "\n".join(s) + "\n(empty)\n"
    s.append("| Endpoint | events | " + " | ".join(MNAME[k] for k in MODELS) + " |")
    s.append("|---|---|" + "---|" * len(MODELS))
    for ep in eps:
        r = res["eps"].get(ep)
        if not r or not r["models"]:
            continue
        for mt, lab in (("auroc", "AUROC"), ("auprc", "AUPRC"), ("oe", "O/E")):
            s.append(f"| {EPN[ep]} {lab} | {r['events']:,} | " + " | ".join(f3(r["models"][k][mt]) for k in MODELS) + " |")
    s.append("")
    s.append("| Endpoint | metric | " + " | ".join(DIFFS) + " |")
    s.append("|---|---|" + "---|" * len(DIFFS))
    for ep in eps:
        r = res["eps"].get(ep)
        if not r or not r["diffs"]:
            continue
        for mt, lab in (("auroc", "dAUROC"), ("auprc", "dAUPRC")):
            s.append(f"| {EPN[ep]} | {lab} | " + " | ".join(ci(r["diffs"][d][mt]) for d in DIFFS) + " |")
    return "\n".join(s) + "\n"


# ---------------------------------------------------------------- task 1
def task1(e, P, low, B, out, md):
    log("task1: SQL")
    coh = f"read_parquet('{ROOT}/data/eicu_cohort72.parquet')"
    base = f"""
    WITH coh AS (SELECT stay_id FROM {coh}),
    p AS (SELECT patientunitstayid sid, try_cast(admissionweight AS DOUBLE) aw, try_cast(dischargeweight AS DOUBLE) dw
          FROM {rd('patient')}),
    i AS (SELECT patientunitstayid sid, floor(infusionoffset/60)::INT hr, lower(drugname) dn,
                 try_cast(drugrate AS DOUBLE) rate, try_cast(patientweight AS DOUBLE) pw
          FROM {rd('infusionDrug')}
          WHERE infusionoffset >= 0 AND infusionoffset < {72 * 60}
            AND (lower(drugname) LIKE '%norepinephrine%' OR lower(drugname) LIKE '%levophed%')),
    j AS (SELECT i.sid, i.hr, i.pw, p.aw, p.dw FROM i JOIN p USING (sid) SEMI JOIN coh ON coh.stay_id = i.sid
          WHERE i.rate IS NOT NULL AND i.dn LIKE '%mcg/min%' AND i.dn NOT LIKE '%mcg/kg/min%')
    """
    strict = duckdb.sql(base + "SELECT DISTINCT sid, hr FROM j WHERE pw IS NULL AND aw IS NULL AND dw > 0").df()
    broad = duckdb.sql(base + "SELECT DISTINCT sid, hr FROM j WHERE (pw IS NULL OR pw <= 0) AND (aw IS NULL OR aw <= 0) AND dw > 0").df()
    n_ne_stays = duckdb.sql(base + "SELECT count(DISTINCT sid), count(*) FROM (SELECT DISTINCT sid, hr FROM j)").fetchall()[0]
    log(f"task1 strict: stays={strict.sid.nunique()} hours={len(strict)}; broad: stays={broad.sid.nunique()} hours={len(broad)}")
    sid = e["stay_id"]
    L = e["landmark"].astype(int)
    ust = np.unique(sid)
    pos = pd.Series(np.arange(len(ust)), index=ust)
    out1 = {"mcg_min_ne_stays_all": int(n_ne_stays[0]), "mcg_min_ne_stayhours_all": int(n_ne_stays[1]), "defs": {}}
    sens_defs = {}
    for name, df in (("strict_null", strict), ("broad_le0", broad)):
        stays = df.sid.unique()
        in_e = np.intersect1d(stays, ust)
        low_stays = np.unique(sid[low])
        Amat = np.zeros((len(ust), 74), np.int32)
        m = df[df.sid.isin(ust)]
        Amat[pos[m.sid.values].values, m.hr.values + 1] = 1   # hour h -> column h+1 (cumulative)
        cs = np.cumsum(Amat, 1)
        s_i = pos[sid].values
        lo = np.maximum(L - 48, 0)
        aff_row = (cs[s_i, L] - cs[s_i, lo]) > 0
        aff_stay_row = np.isin(sid, stays)
        d = {"stays": int(len(stays)), "stay_hours": int(len(df)), "stays_in_eval_set": int(len(in_e)),
             "stays_in_low_tertile": int(len(np.intersect1d(in_e, low_stays))),
             "eval_rows_total": int(len(sid)), "rows_of_affected_stays": int(aff_stay_row.sum()),
             "rows_with_affected_hour_in_window": int(aff_row.sum()),
             "rows_with_affected_hour_in_window_low": int((aff_row & low).sum()),
             "rows_of_affected_stays_low": int((aff_stay_row & low).sum()),
             "y24_events_in_affected_rows": int(e["y24"][aff_row].sum()), "yhosp_events_in_affected_rows": int(e["yhosp"][aff_row].sum())}
        out1["defs"][name] = d
        sens_defs[name] = (aff_row, aff_stay_row)
        log(f"task1 {name}: {d}")
    out["task1"] = out1
    # sensitivity on the strict definition (actual extraction behaviour)
    aff_row, aff_stay = sens_defs["strict_null"]
    ones = np.ones(len(sid), bool)
    sens = {}
    eps = ["y24", "yhosp"]
    for pop, pm in (("all", ones), ("low", low)):
        for var, m in (("with_all", pm), ("excl_affected_stays", pm & ~aff_stay), ("excl_affected_windows", pm & ~aff_row)):
            log(f"task1 sens {pop}/{var}")
            sens[f"{pop}/{var}"] = block(e, P, e["site"], m, eps, B)
    out1["sensitivity"] = sens
    out1["sql_fragment_corrected"] = CORRECTED_SQL
    md.append("## 1. Discharge-weight fallback in the norepinephrine conversion\n")
    md.append("Extraction (`src/extract_eicu.py`): `weight = coalesce(admissionweight, dischargeweight)`; norepinephrine mcg/min rates are "
              "divided by `coalesce(infusionDrug.patientweight, weight)`. Window: infusion offsets in [0, 72 h) minutes from unit admission, cohort = `eicu_cohort72`. "
              "Fallback = NE hourly observation in mcg/min units with infusion patientweight NULL, admissionweight NULL and dischargeweight > 0 (strict, what the code does). "
              "Broad = NULL or <= 0 for both weights (a zero weight does not trigger the fallback in the code, so broad over-counts).\n")
    md.append(f"Context: {out1['mcg_min_ne_stays_all']:,} cohort stays / {out1['mcg_min_ne_stayhours_all']:,} stay-hours have NE in mcg/min units.\n")
    md.append("| quantity | strict (code behaviour) | broad (<=0 too) |\n|---|---|---|")
    labs = [("stays", "affected cohort stays"), ("stay_hours", "affected stay-hours"), ("stays_in_eval_set", "stays in evaluated eICU set"),
            ("stays_in_low_tertile", "stays in low-testing tertile"), ("rows_of_affected_stays", "evaluated reassessments of affected stays"),
            ("rows_with_affected_hour_in_window", "reassessments with affected hour in the 48-h input window"),
            ("rows_with_affected_hour_in_window_low", "  ... of which low-testing"),
            ("y24_events_in_affected_rows", "24-h deaths among window-affected reassessments")]
    for k, lab in labs:
        md.append(f"| {lab} | {out1['defs']['strict_null'][k]:,} | {out1['defs']['broad_le0'][k]:,} |")
    md.append(f"\nEvaluated reassessments in total: {len(sid):,}; low-testing: {int(low.sum()):,}.\n")
    md.append("### Sensitivity (strict definition)\n")
    for pop in ("all", "low"):
        for var in ("with_all", "excl_affected_stays", "excl_affected_windows"):
            md.append(md_models(sens[f"{pop}/{var}"], eps, f"{pop} eICU, {var}"))
    md.append("### Corrected SQL fragment (admission weight or infusion weight only)\n```sql\n" + CORRECTED_SQL + "\n```\n")


CORRECTED_SQL = """-- pat: weight must NOT fall back to dischargeweight (post-stay information)
coalesce(admissionweight, NULL) AS weight          -- i.e. admissionweight only
...
ne AS (
  SELECT i.stay_id, floor(i.o/60)::INT AS hour, 'ne' var,
         max(CASE WHEN dn LIKE '%mcg/kg/min%' THEN rate
                  WHEN dn LIKE '%mcg/min%' AND coalesce(NULLIF(pw, 0), NULLIF(c.weight, 0)) > 0
                       THEN rate / coalesce(NULLIF(pw, 0), NULLIF(c.weight, 0)) END) AS value   -- infusion weight, else admission weight; else NULL
  FROM inf i JOIN cohort c USING (stay_id)
  WHERE (dn LIKE '%norepinephrine%' OR dn LIKE '%levophed%') AND rate IS NOT NULL GROUP BY ALL
)"""


# ---------------------------------------------------------------- task 2
def task2(e, P, low, B, out, md):
    log("task2: SQL")
    q = f"""SELECT patientunitstayid sid, cplitemoffset ofs,
      CASE WHEN cplgroup='Care Limitation' AND cplitemvalue IN ('Do not resuscitate','No CPR') THEN 'dnr'
           WHEN cplgroup='Care Limitation' AND cplitemvalue='Comfort measures only' THEN 'comfort'
           WHEN cplgroup='Ordered Protocols' AND cplitemvalue='End of life' THEN 'comfort'
           WHEN cplgroup='Care Limitation' AND cplitemvalue IN ('No augmentation of care','No vasopressors/inotropes') THEN 'withdraw'
           WHEN cplgroup='Care Limitation' AND cplitemvalue IN ('No intubation','No cardioversion','No blood products','No blood draws') THEN 'otherlim'
      END cat FROM {rd('carePlanGeneral')}
      WHERE (cplgroup='Care Limitation' OR (cplgroup='Ordered Protocols' AND cplitemvalue='End of life')) AND cplitemoffset IS NOT NULL
      UNION ALL
      SELECT patientunitstayid, cpleolsaveoffset, 'eolrec' FROM {rd('carePlanEOL')} WHERE cpleolsaveoffset IS NOT NULL"""
    df = duckdb.sql(f"SELECT sid, cat, min(ofs) ofs FROM ({q}) WHERE cat IS NOT NULL GROUP BY 1,2").df()
    cats = ["dnr", "comfort", "withdraw", "otherlim", "eolrec"]
    sid = e["stay_id"]
    Lmin = e["landmark"].astype(float) * 60
    first = {}
    for c in cats:
        d = df[df.cat == c].set_index("sid")["ofs"]
        first[c] = pd.Series(sid).map(d).values.astype(float)     # NaN if never charted
    prior = {c: (first[c] <= Lmin) for c in cats}                  # NaN comparison -> False
    prior["comfort_or_withdrawal"] = prior["comfort"] | prior["withdraw"]
    prior["any_limitation"] = np.logical_or.reduce([prior[c] for c in cats])
    groups = ["dnr", "comfort", "withdraw", "comfort_or_withdrawal", "otherlim", "eolrec", "any_limitation"]
    y24 = e["y24"].astype(bool)
    ust = np.unique(sid)
    last = pd.Series(e["landmark"]).groupby(sid).transform("max").values == e["landmark"]   # latest evaluated landmark per stay
    cnt = {}
    for g in groups:
        pg = prior[g]
        d = {}
        for pop, pm in (("all", np.ones(len(sid), bool)), ("low", low)):
            lm = pm & last
            d[pop] = {"rows": int(pm.sum()), "rows_with_prior": int((pg & pm).sum()), "share_rows": float((pg & pm).sum() / pm.sum()),
                      "stays": int(lm.sum()), "stays_with_prior_by_last_landmark": int((pg & lm).sum()),
                      "share_stays": float((pg & lm).sum() / lm.sum()),
                      "y24_deaths": int((y24 & pm).sum()), "y24_deaths_with_prior": int((y24 & pg & pm).sum()),
                      "share_y24_deaths": float((y24 & pg & pm).sum() / (y24 & pm).sum()),
                      "y24_rate_with_prior": float(y24[pg & pm].mean()) if (pg & pm).any() else None,
                      "y24_rate_without_prior": float(y24[~pg & pm].mean())}
        cnt[g] = d
        log(f"task2 {g}: all rows {d['all']['share_rows']:.3f} deaths {d['all']['share_y24_deaths']:.3f}")
    out["task2"] = {"counts": cnt, "categories": {
        "dnr": "Care Limitation: Do not resuscitate, No CPR",
        "comfort": "Care Limitation: Comfort measures only; Ordered Protocols: End of life",
        "withdraw": "Care Limitation: No augmentation of care, No vasopressors/inotropes",
        "comfort_or_withdrawal": "comfort or withdraw",
        "otherlim": "Care Limitation: No intubation, No cardioversion, No blood products, No blood draws",
        "eolrec": "carePlanEOL record (cpleolsaveoffset)", "any_limitation": "dnr or comfort or withdraw or otherlim or eolrec"},
        "n_stays_with_each_item_total": {c: int((df.cat == c).sum()) for c in cats}}
    sens = {}
    ones = np.ones(len(sid), bool)
    for pop, pm in (("low", low), ("all", ones)):
        for var, m in (("with_all", pm), ("excl_comfort_or_withdrawal", pm & ~prior["comfort_or_withdrawal"]),
                       ("excl_any_limitation", pm & ~prior["any_limitation"])):
            log(f"task2 sens {pop}/{var}")
            sens[f"{pop}/{var}"] = block(e, P, e["site"], m, ["y24"], B)
    out["task2"]["sensitivity"] = sens
    md.append("## 2. Treatment limitation / comfort care\n")
    md.append("Source: `carePlanGeneral` (`cplgroup`, `cplitemvalue`, `cplitemoffset`; minutes from unit admission) and `carePlanEOL` "
              "(columns: cpleolid, patientunitstayid, cpleolsaveoffset, cpleoldiscussionoffset, activeupondischarge; no categorical item, so a record is "
              "treated as an end-of-life documentation flag at `cpleolsaveoffset`). Landmarks are hours from unit admission, so an order counts as prior if "
              "`offset <= landmark*60` (negative offsets included). Categories:\n")
    for g, t in out["task2"]["categories"].items():
        md.append(f"- `{g}`: {t}")
    md.append("\nShares of reassessments, stays (order charted by the stay's latest evaluated landmark), and 24-h deaths preceded by an order:\n")
    md.append("| order type | pop | rows with prior | % rows | % stays | 24-h deaths | % deaths preceded | 24-h rate with / without prior |\n|---|---|---|---|---|---|---|---|")
    for g in groups:
        for pop in ("all", "low"):
            d = cnt[g][pop]
            wr = "n/a" if d["y24_rate_with_prior"] is None else f3(d["y24_rate_with_prior"])
            md.append(f"| {g} | {pop} | {d['rows_with_prior']:,}/{d['rows']:,} | {100 * d['share_rows']:.1f} | {100 * d['share_stays']:.1f} | "
                      f"{d['y24_deaths_with_prior']:,}/{d['y24_deaths']:,} | {100 * d['share_y24_deaths']:.1f} | {wr} / {f3(d['y24_rate_without_prior'])} |")
    md.append("\n### Sensitivity: 24-h endpoint after excluding reassessments with a prior order\n")
    for pop in ("low", "all"):
        for var in ("with_all", "excl_comfort_or_withdrawal", "excl_any_limitation"):
            md.append(md_models(sens[f"{pop}/{var}"], ["y24"], f"{pop} eICU, {var}"))


# ---------------------------------------------------------------- task 3
def task3(e, P, tert, hr, big, B, out, md):
    site = e["site"]
    info = {"formation": "qcut(3) of the hospital-level mean observation rate (channels 7,13,14,16,20,21 of m, mean over window and channels, "
                         "averaged over a hospital's rows) computed over reassessment rows (hospital value repeated per row), among hospitals with >=200 reassessments"}
    nh_all = len(np.unique(site))
    info["hospitals_total"] = nh_all
    info["hospitals_ge200"] = int(len(np.unique(site[big])))
    info["rows_in_small_hospitals_excluded"] = int((~big).sum())
    res = {}
    for t in ("low", "mid", "high"):
        m = tert == t
        hs = np.unique(site[m])
        info[t] = {"hospitals": int(len(hs)), "rows": int(m.sum()), "obs_rate_min": float(hr[m].min()), "obs_rate_max": float(hr[m].max()),
                   "y24_rate": float(e["y24"][m].mean()), "yhosp_rate": float(e["yhosp"][m].mean())}
        log(f"task3 {t}: {info[t]}")
        res[t] = block(e, P, site, m, EPS, B)
    out["task3"] = {"info": info, "results": res}
    md.append("## 3. Testing tertiles\n")
    md.append(f"Formation: {info['formation']}. {info['hospitals_ge200']} of {nh_all} hospitals have >=200 reassessments "
              f"({info['rows_in_small_hospitals_excluded']:,} rows in smaller hospitals are excluded from all tertiles).\n")
    md.append("| tertile | hospitals | reassessments | obs. rate range | 24-h mortality | in-hosp. mortality |\n|---|---|---|---|---|---|")
    for t in ("low", "mid", "high"):
        d = info[t]
        md.append(f"| {t} | {d['hospitals']} | {d['rows']:,} | {d['obs_rate_min']:.3f}-{d['obs_rate_max']:.3f} | {d['y24_rate']:.4f} | {d['yhosp_rate']:.4f} |")
    md.append("")
    for t in ("low", "mid", "high"):
        md.append(md_models(res[t], EPS, f"{t}-testing tertile"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    d = np.load(f"{ROOT}/data/eicu_dyn_tensor.npz", allow_pickle=True)   # skip x (not needed; slow to decompress)
    e = {k: d[k] for k in d.files if k != "x"}
    n = len(e["y24"])
    log(f"eICU dyn rows={n} hospitals={len(np.unique(e['site']))} stays={len(np.unique(e['stay_id']))}")
    P = load_preds(n)
    tert, hr, big = tertile_labels(e)
    low = tert == "low"
    out = {"B": a.B, "seeds": SEEDS, "models": MODELS, "n_rows": int(n)}
    md = ["# eICU-CRD revision checks (W models)\n",
          f"Seed-ensemble (seeds {SEEDS}) predictions; hospital-cluster bootstrap B={a.B}, RandomState(0); diffs = first minus second model; "
          "95% percentile CI. Aggregates only.\n"]
    for k in a.tasks:
        {1: lambda: task1(e, P, low, a.B, out, md), 2: lambda: task2(e, P, low, a.B, out, md),
         3: lambda: task3(e, P, tert, hr, big, a.B, out, md)}[k]()
    out["runtime_s"] = time.time() - t0
    os.makedirs(f"{ROOT}/results/rev", exist_ok=True)
    suffix = "" if a.tasks == [1, 2, 3] else "_t" + "".join(map(str, a.tasks))
    with open(f"{ROOT}/results/rev/eicu_checks_W{suffix}.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(f"{ROOT}/paper/notes/rev_eicu_checks{suffix}.md", "w") as f:
        f.write("\n".join(md))
    log("done")


if __name__ == "__main__":
    main()
