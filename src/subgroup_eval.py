"""Subgroup discrimination/calibration (age, sex, window acuity): backbone W_base vs rate-level W_thin{H,E} vs three-scale
W_prop{H,E}, Hallym (patient clusters) and low-testing eICU-CRD (hospital clusters); 24-h horizon, seeds 2-6 ensembles,
cluster bootstrap B = 1000 restricted to each subgroup. Aggregates only.
Usage (from src/): python subgroup_eval.py -> results/subgroup_W.json, paper/notes/subgroup_results.md"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
import train as T
import obsprofile as PR
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric
from link_eval import low_tertile

R = T.ROOT
SEEDS = (2, 3, 4, 5, 6)
B = 1000
OE = lambda y, p: float(y.mean() / p.mean())
NAMES = ("backbone", "rate", "three")
CONTRASTS = [("three", "backbone"), ("rate", "backbone"), ("three", "rate")]
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"


def demog(coh, stay_id):
    c = pd.read_parquet(f"{R}/data/{coh}.parquet").drop_duplicates("stay_id").set_index("stay_id").reindex(stay_id)
    a = c["age"].astype(str).str.strip().replace({"> 89": "90", ">89": "90"})   # eICU top-codes ages above 89
    age = pd.to_numeric(a, errors="coerce").values
    g = c["gender"].astype(str).str.strip().str.lower()
    female = g.str.startswith(("f", "w", "여")) | (g == "2")              # Hallym codes sex as 1 = male, 2 = female
    known = g.str.startswith(("f", "w", "여", "m", "남")) | g.isin(["1", "2"])
    return age, female.values, known.values


def subgroup(y, P, cl, sid, g):
    y, P, cl, sid = y[g], {k: v[g] for k, v in P.items()}, cl[g], sid[g]
    ev = int(len({s for s in sid[y > 0]}))
    r = {"n": int(len(y)), "event_rows": int(y.sum()), "event_stays": ev, "small": ev < 10}
    if not 0 < y.sum() < len(y):
        return r
    idx = [i for i in boot_idx(cl, B, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
    for f, fn in (("auroc", A), ("auprc", AP), ("oe", OE)):
        pt = {k: float(fn(y, v)) for k, v in P.items()}
        bm = {k: boot_metric(fn, y, v, idx) for k, v in P.items()}
        r[f] = {"point": {k: [pt[k], *ci(bm[k])] for k in P},
                **{f"{a}-{b}": [pt[a] - pt[b], *ci(bm[a] - bm[b])] for a, b in CONTRASTS}}
    return r


def main():
    d = T.load("mimic_dyn")
    stats = T.fit_stats(d["x"])
    i0 = np.random.RandomState(0).permutation(len(d["x"]))[:40000]
    acu = PR.BlockAcuity().fit(d["x"][i0], d["yhosp"][i0])
    out = {}
    for name, key, coh, tg in (("Hallym", "hallym_dyn", "hallym_cohort72", "H"), ("eICU-low", "eicu_dyn", "eicu_cohort72", "E")):
        ds = T.load(key)
        msk = np.ones(len(ds["y24"]), bool) if tg == "H" else low_tertile(ds)
        cl = ds["subject_id"] if tg == "H" else ds["site"][msk]
        get = (lambda t: frozen_preds(t, ds, stats, dev)) if tg == "H" else (lambda t: np.load(f"{R}/results/preds/{t}.npz")["ext"])
        pfx = dict(zip(NAMES, ("W_base", f"W_thin{tg}", f"W_prop{tg}")))
        P = {k: np.mean([get(f"{v}_s{s}")[msk][:, 0] for s in SEEDS], 0) for k, v in pfx.items()}
        y = ds["y24"][msk].astype(float)
        sid = np.asarray(ds["stay_id"])[msk]
        age, female, known = demog(coh, sid)
        with np.errstate(all="ignore"):
            aw = np.nanmean(acu(ds["x"][msk]), 1)
        at = pd.qcut(pd.Series(aw).rank(method="first"), 3, labels=False).values
        okage = ~np.isnan(age)
        G = {"all": np.ones(len(y), bool), "age <65": okage & (age < 65), "age >=65": okage & (age >= 65),
             "female": known & female, "male": known & ~female,
             "acuity low": at == 0, "acuity mid": at == 1, "acuity high": at == 2}
        out[name] = {}
        for sn, g in G.items():
            out[name][sn] = subgroup(y, P, cl, sid, g)
            r = out[name][sn]
            print(name, sn, r["n"], r["event_stays"], {k: round(v[0], 3) for k, v in r.get("auroc", {"point": {}})["point"].items()}, flush=True)
    json.dump(out, open(f"{R}/results/subgroup_W.json", "w"), indent=1, default=float)
    write_md(out)


def write_md(out):
    c = lambda n: str(n) if n >= 10 else "<10"
    fmt = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
    L = ["# 하위집단 분석 (연령, 성별, 급성도): 결과", "",
         "24 h 예측, 시드 2–6 앙상블. 95% CI는 하위집단 내 클러스터 부트스트랩(B = 1000; Hallym 환자, eICU 병원). "
         "급성도 3분위는 각 대상의 평가 행 내에서 계산. 10 미만 집계는 `<10`으로 표시, 사건 stay 10 미만은 † (small). 원자료: `results/subgroup_W.json`.", ""]
    for name, R_ in out.items():
        L += [f"## {name}", "", "| 하위집단 | n | 사건 stay | AUROC 백본 | AUROC 비율 | AUROC 3-스케일 | 3-스케일 − 백본 AUROC (CI) | 비율 − 백본 AUROC (CI) | O/E 백본 | O/E 비율 | O/E 3-스케일 |",
              "|---" * 11 + "|"]
        for sn, r in R_.items():
            s = sn + (" †" if r["small"] else "")
            if "auroc" not in r:
                L.append(f"| {s} | {c(r['n'])} | {c(r['event_stays'])} |" + " NA |" * 8)
                continue
            a, o = r["auroc"], r["oe"]["point"]
            L.append(f"| {s} | {c(r['n'])} | {c(r['event_stays'])} | " + " | ".join(f"{a['point'][k][0]:.3f}" for k in NAMES)
                     + f" | {fmt(a['three-backbone'])} | {fmt(a['rate-backbone'])} | " + " | ".join(f"{o[k][0]:.2f}" for k in NAMES) + " |")
        L.append("")
    open(f"{R}/paper/notes/subgroup_results.md", "w").write("\n".join(L) + "\n")
    print("written paper/notes/subgroup_results.md", flush=True)


if __name__ == "__main__":
    main()
