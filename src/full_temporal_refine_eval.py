"""Full-data (main design) versions of two pre-registered analyses at the Hallym hospitals.
(1) Temporal profile freeze (paper/notes/temporal_prereg.md): later-period patients only; backbone W_base, all-period
    three-scale W_propH and rate-level W_thinH, earlier-period three-scale WF_propHe and rate-level WF_thinHe.
(2) Post hoc profile refinement (paper/notes/profile_refine_prereg.md): V3 refined three-scale WF_refH versus W_propH,
    W_thinH and W_base on all Hallym patients, 24-h/48-h/7-day/in-hospital.
Seeds 2-6 ensembles; patient-cluster bootstrap B = 1000.
Usage: python full_temporal_refine_eval.py -> results/temporal_full_W.json, results/refine_full_W.json, paper/notes/*.md"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
import train as T
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric

R = T.ROOT
SEEDS = (2, 3, 4, 5, 6)
B = 1000
OE = lambda y, p: float(y.mean() / p.mean())
BASE = {"data": "_dyn", "bs": 1024, "avail": True, "patience": 6, "enc": {"dynpatch": True, "dyn_mode": "hard", "clean": True, "lstm_h": 256}}
THREE = {"scheme": "mix", "fix_rand_vitals": True, "parts": ["sel", "cad", "vitcad", "doccad"]}
NEW = {"WF_propHe": {"target": "hallym_dyn:sites@early", **THREE},
       "WF_thinHe": {"target": "hallym_dyn:sites@early", "simple": True},
       "WF_refH": {"target": "hallym_dyn:sites", **THREE, "free_slope": True, "panel": True}}
HZ = (("24h", 0, "y24"), ("48h", 1, "y48"), ("7d", 2, "y168"), ("hosp", 3, "yhosp"))


def register():
    p = f"{R}/results/runs_quick.jsonl"
    have = {json.loads(l)["tag"] for l in open(p) if l.strip()}
    with open(p, "a") as fh:
        for pfx, prof in NEW.items():
            for s in SEEDS:
                tag = f"{pfx}_s{s}"
                if tag not in have and os.path.exists(f"{R}/results/preds/{tag}.pt"):
                    fh.write(json.dumps({"tag": tag, "model": "hpf_noq", "seed": s, "cfg": {**BASE, "profile": prof}}) + "\n")


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def compare(P, h, mask, contrasts, hz_list, cl):
    out = {"n": int(mask.sum())}
    for hz, j, ycol in hz_list:
        y = h[ycol][mask]
        idx = [i for i in boot_idx(cl, B, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
        r = {"events": int(y.sum())}
        for f, fn in (("auroc", A), ("auprc", AP), ("oe", OE)):
            if f == "oe" and hz != "24h":
                continue
            pt = {k: float(fn(y, p[:, j])) for k, p in P.items()}
            bm = {k: boot_metric(fn, y, p[:, j], idx) for k, p in P.items()}
            r[f] = {"point": pt, **{f"{a}-{b}": [pt[a] - pt[b], *ci(bm[a] - bm[b])] for a, b in contrasts}}
        out[hz] = r
        print(hz, json.dumps({f: {k: round(v, 3) for k, v in r[f]["point"].items()} for f in ("auroc", "auprc", "oe") if f in r}), flush=True)
    return out


def md(title, prereg, raw, res, models, contrasts, note):
    fmt = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
    L = [f"# {title}", "", f"사전 등록: `{prereg}`. 원자료: `{raw}`.", "", note, ""]
    for hz in [k for k in res if isinstance(res[k], dict)]:
        r = res[hz]; fs = [f for f in ("auroc", "auprc", "oe") if f in r]
        L += [f"## {hz} (사건 {r['events']})", "", "| 지표 | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
        L += [f"| {f.upper()} | " + " | ".join(f"{r[f]['point'][k]:.3f}" for k in models) + " |" for f in fs]
        L += ["", "| 대비 | " + " | ".join(f.upper() for f in fs) + " |", "|---" * (len(fs) + 1) + "|"]
        L += [f"| {a} − {b} | " + " | ".join(fmt(r[f][f"{a}-{b}"]) for f in fs) + " |" for a, b in contrasts]
        L.append("")
    open(f"{R}/{raw.replace('results/', 'paper/notes/').replace('_W.json', '_results.md')}", "w").write("\n".join(L) + "\n")


def main(only_temporal=False, only_refine=False):
    register()
    d = T.load("mimic_dyn")
    stats = T.fit_stats(d["x"])
    h = T.load("hallym_dyn")
    get = lambda pfx: np.mean([frozen_preds(f"{pfx}_s{s}", h, stats, "cpu") for s in SEEDS], 0)
    P = {k: get(v) for k, v in {"backbone": "W_base", "three_all": "W_propH", "rate_all": "W_thinH",
                               "three_early": "WF_propHe", "rate_early": "WF_thinHe", "refined": "WF_refH"}.items()
         if not (only_temporal and k == "refined") and not (only_refine and k in ("three_early", "rate_early"))}
    pf = np.load(f"{R}/data/hallym_period.npz", allow_pickle=True)
    yr = dict(zip(pf["stay_id"].tolist(), pf["year"].tolist()))
    late = np.array([yr[s] >= int(pf["cut"]) for s in h["stay_id"]])
    if only_refine:
        late = None
    # (1) temporal
    tm = ["backbone", "three_all", "rate_all", "three_early", "rate_early"]
    tc = [] if only_refine else [("three_early", "backbone"), ("rate_early", "backbone"), ("three_early", "three_all"),
          ("rate_early", "rate_all"), ("three_early", "rate_early")]
    if not only_refine:
      print("== temporal (later-period patients)")
    tres = compare({k: P[k][late] for k in tm}, {c: h[c] for c in ("y24", "y48")}, late, tc, HZ[:2], h["subject_id"][late])
    tres["cut"] = int(pf["cut"])
    json.dump(tres, open(f"{R}/results/temporal_full_W.json", "w"), indent=1)
    md("시간적 프로파일 고정 (Hallym, 전체 데이터 본 설계): 결과", "paper/notes/temporal_prereg.md", "results/temporal_full_W.json",
       tres, tm, tc, f"분할 {tres['cut']}년 1월 1일, 이후 환자만 평가 (n = {tres['n']}). 본 설계(전체 개발 데이터, 시드 2–6).")
    if only_temporal:
        return
    # (2) refinement
    rm = ["backbone", "rate_all", "three_all", "refined"]
    rc = [("refined", "three_all"), ("refined", "rate_all"), ("refined", "backbone")]
    allm = np.ones(len(h["y24"]), bool)
    print("== refinement (all Hallym patients)")
    rres = compare({k: P[k] for k in rm}, h, allm, rc, HZ, h["subject_id"])
    json.dump(rres, open(f"{R}/results/refine_full_W.json", "w"), indent=1)
    md("프로파일 정제 V3 (Hallym, 사후 분석): 결과", "paper/notes/profile_refine_prereg.md", "results/refine_full_W.json",
       rres, rm, rc, "V3 = 병원별 선택 기울기 + 검사 패널 단위 제거. 본 설계(전체 개발 데이터, 시드 2–6).")
    print("written")


if __name__ == "__main__":
    import sys
    main(only_temporal="--temporal" in sys.argv)
