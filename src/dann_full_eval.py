"""Domain-adversarial comparator in the main full-data design (paper/notes/dann_prereg.md; same w = 1).
WF_dan{H,E} (seeds 2-6) versus backbone W_base, rate-level W_thin{H,E} and three-scale W_prop{H,E}; seed ensembles;
Hallym patient-cluster and low-testing eICU-CRD hospital-cluster bootstrap, B = 1000.
Usage: python dann_full_eval.py  -> results/dann_full_W.json, paper/notes/dann_full_results.md"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
import train as T
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric
from link_eval import low_tertile

R = T.ROOT
SEEDS = (2, 3, 4, 5, 6)
B = 1000
OE = lambda y, p: float(y.mean() / p.mean())
CFG = {"data": "_dyn", "bs": 1024, "avail": True, "patience": 6,
       "enc": {"dynpatch": True, "dyn_mode": "hard", "clean": True, "lstm_h": 256}}
TGT = {"H": "hallym_dyn", "E": "eicu_dyn:low"}
CONTRASTS = [("dann", "backbone"), ("rate", "dann"), ("three", "dann")]


def register():
    p = f"{R}/results/runs_quick.jsonl"
    have = {json.loads(l)["tag"] for l in open(p) if l.strip()}
    with open(p, "a") as fh:
        for tg, t in TGT.items():
            for s in SEEDS:
                tag = f"WF_dan{tg}_s{s}"
                if tag not in have and os.path.exists(f"{R}/results/preds/{tag}.pt"):
                    fh.write(json.dumps({"tag": tag, "model": "hpf_noq", "seed": s,
                                         "cfg": {**CFG, "dann": {"target": t, "w": 1.0}}}) + "\n")


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    register()
    d = T.load("mimic_dyn")
    stats = T.fit_stats(d["x"])
    out = {}
    for tg in ("H", "E"):
        if tg == "H":
            h = T.load("hallym_dyn")
            msk, ys, cl = np.ones(len(h["y24"]), bool), h, h["subject_id"]
            get = lambda t: frozen_preds(t, h, stats, "cpu")
        else:
            e = T.load("eicu_dyn")
            msk = low_tertile(e); ys, cl = e, e["site"][msk]
            get = lambda t: np.load(f"{R}/results/preds/{t}.npz")["ext"]
        pfx = {"backbone": "W_base", "dann": f"WF_dan{tg}", "rate": f"W_thin{tg}", "three": f"W_prop{tg}"}
        seed_p = {k: {s: get(f"{v}_s{s}")[msk] for s in SEEDS} for k, v in pfx.items()}
        res = {}
        for hz, j in (("24h", 0), ("48h", 1)):
            y = ys[f"y{hz[:-1]}"][msk]
            P = {k: np.mean([p[:, j] for p in v.values()], 0) for k, v in seed_p.items()}
            idx = [i for i in boot_idx(cl, B, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
            r = {"n": int(len(y)), "events": int(y.sum()),
                 "auroc_per_seed": {k: {s: float(A(y, p[:, j])) for s, p in v.items()} for k, v in seed_p.items()}}
            for f, fn in (("auroc", A), ("auprc", AP), ("oe", OE)):
                if f == "oe" and hz != "24h":
                    continue
                pt = {k: float(fn(y, v)) for k, v in P.items()}
                bm = {k: boot_metric(fn, y, v, idx) for k, v in P.items()}
                r[f] = {"point": {k: [pt[k], *ci(bm[k])] for k in P},
                        **{f"{a}-{b}": [pt[a] - pt[b], *ci(bm[a] - bm[b])] for a, b in CONTRASTS}}
            res[hz] = r
            print(tg, hz, json.dumps({f: {k: round(v[0], 3) for k, v in r[f]["point"].items()} for f in ("auroc", "auprc", "oe") if f in r}),
                  "| dann per seed", {s: round(a, 3) for s, a in r["auroc_per_seed"]["dann"].items()}, flush=True)
        out[tg] = res
    json.dump(out, open(f"{R}/results/dann_full_W.json", "w"), indent=1, default=float)
    write_md(out)


def write_md(out):
    fmt = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
    name = {"H": "Hallym", "E": "저검사 eICU-CRD"}
    L = ["# DANN 비교 (전체 데이터 본 설계): 결과", "",
         "사전 등록: `paper/notes/dann_prereg.md` (w = 1). 코드: `src/dann_full_eval.py`. 원자료: `results/dann_full_W.json`.", "",
         "조건: 본 설계와 동일 (전체 개발 데이터, 최대 40 epoch, patience 6, 시드 2–6 앙상블). 95% CI는 Hallym 환자 클러스터, "
         "eICU 병원 클러스터 부트스트랩(B = 1000). DANN 학습은 연구실 RTX 4070 SUPER.", ""]
    for tg in ("H", "E"):
        for hz, r in out[tg].items():
            fs = [f for f in ("auroc", "auprc", "oe") if f in r]
            L += [f"## {name[tg]} {hz} (n = {r['n']}, 사망 {r['events']})", "",
                  "| 지표 | 백본 | DANN | 비율 수준 | 3-스케일 | " + " | ".join(f"{a} − {b}" for a, b in CONTRASTS) + " |",
                  "|---" * (5 + len(CONTRASTS)) + "|"]
            for f in fs:
                p = r[f]["point"]
                L.append(f"| {f.upper()} | " + " | ".join(f"{p[k][0]:.3f}" for k in ("backbone", "dann", "rate", "three")) + " | "
                         + " | ".join(fmt(r[f][f"{a}-{b}"]) for a, b in CONTRASTS) + " |")
            L += ["", "시드별 AUROC: " + "; ".join(f"{k} " + ", ".join(f"{a:.3f}" for a in v.values())
                                                for k, v in r["auroc_per_seed"].items()), ""]
    open(f"{R}/paper/notes/dann_full_results.md", "w").write("\n".join(L) + "\n")
    print("written paper/notes/dann_full_results.md")


if __name__ == "__main__":
    main()
