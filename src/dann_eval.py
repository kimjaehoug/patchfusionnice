"""Domain-adversarial comparator evaluation (paper/notes/dann_prereg.md).
DANN (WDAN{H,E}, seeds 2-5) versus backbone (WXRbase) and full re-observation (WXRfull{H,E}) of the same controlled
setting; seed ensembles; Hallym patient-cluster and low-testing eICU-CRD hospital-cluster bootstrap, B = 1000.
Usage: python dann_eval.py  -> results/dann_W.json, paper/notes/dann_results.md"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
import train as T
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric
from link_eval import low_tertile

R = T.ROOT
SEEDS = (2, 3, 4, 5)
B = 1000
OE = lambda y, p: float(y.mean() / p.mean())
CFG = {"data": "_dyn", "bs": 1024, "avail": True, "enc": {"dynpatch": True, "dyn_mode": "hard", "clean": True, "lstm_h": 256}}
TGT = {"H": "hallym_dyn", "E": "eicu_dyn:low"}


def register():
    p = f"{R}/results/runs_quick.jsonl"
    have = {json.loads(l)["tag"] for l in open(p) if l.strip()}
    with open(p, "a") as fh:
        for tg, t in TGT.items():
            for s in SEEDS:
                tag = f"WDAN{tg}_s{s}"
                if tag not in have and os.path.exists(f"{R}/results/preds/{tag}.pt"):
                    fh.write(json.dumps({"tag": tag, "model": "hpf_noq", "seed": s,
                                         "cfg": {**CFG, "dann": {"target": t, "w": 1.0}}, "best_eps": [10]}) + "\n")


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
        y = ys["y24"][msk]
        seed_p = {pfx: {s: get(f"{pfx}_s{s}")[msk][:, 0] for s in SEEDS} for pfx in ("WXRbase", f"WDAN{tg}", f"WXRfull{tg}")}
        P = {"backbone": np.mean(list(seed_p["WXRbase"].values()), 0), "dann": np.mean(list(seed_p[f"WDAN{tg}"].values()), 0),
             "full": np.mean(list(seed_p[f"WXRfull{tg}"].values()), 0)}
        per_seed = {k: {s: float(A(y, v)) for s, v in seed_p[pfx].items()}
                    for k, pfx in (("backbone", "WXRbase"), ("dann", f"WDAN{tg}"), ("full", f"WXRfull{tg}"))}
        idx = [i for i in boot_idx(cl, B, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
        res = {"n": int(len(y)), "events": int(y.sum()), "auroc_per_seed": per_seed}
        for f, fn in (("auroc", A), ("auprc", AP), ("oe", OE)):
            pt = {k: float(fn(y, v)) for k, v in P.items()}
            bm = {k: boot_metric(fn, y, v, idx) for k, v in P.items()}
            res[f] = {"point": {k: [pt[k], *ci(bm[k])] for k in P},
                      "dann_minus_backbone": [pt["dann"] - pt["backbone"], *ci(bm["dann"] - bm["backbone"])],
                      "full_minus_dann": [pt["full"] - pt["dann"], *ci(bm["full"] - bm["dann"])],
                      "full_minus_backbone": [pt["full"] - pt["backbone"], *ci(bm["full"] - bm["backbone"])]}
        out[tg] = res
        print(tg, json.dumps({f: res[f]["point"] for f in ("auroc", "auprc", "oe")}), json.dumps(per_seed), flush=True)
    json.dump(out, open(f"{R}/results/dann_W.json", "w"), indent=1, default=float)
    write_md(out)


def fmt(v, k=3):
    return f"{v[0]:+.{k}f} ({v[1]:+.{k}f} to {v[2]:+.{k}f})"


def write_md(out):
    name = {"H": "Hallym", "E": "저검사 eICU-CRD"}
    L = ["# Domain-adversarial (DANN) 비교: 결과", "",
         "사전 등록: `paper/notes/dann_prereg.md` (학습 전에 고정, w = 1). 코드: `src/train.py` (cfg `dann`), `src/dann_eval.py`. "
         "원자료: `results/dann_W.json`.", "",
         "조건: 은닉 256, 개발 환자 30%, 10 epoch, 시드 2–5 앙상블, 24-h 사망. 95% CI는 Hallym 환자 클러스터, "
         "eICU 병원 클러스터 부트스트랩(B = 1000). DANN 학습은 연구실 RTX 4070 SUPER에서 했습니다.", ""]
    for tg in ("H", "E"):
        r = out[tg]
        L += [f"## {name[tg]} (n = {r['n']}, 사망 {r['events']})", "",
              "| 지표 | 백본 | DANN | 전체 재관측 | DANN − 백본 | 재관측 − DANN |", "|---|---|---|---|---|---|"]
        for f in ("auroc", "auprc", "oe"):
            p = r[f]["point"]
            L.append(f"| {f.upper()} | {p['backbone'][0]:.3f} | {p['dann'][0]:.3f} | {p['full'][0]:.3f} | "
                     f"{fmt(r[f]['dann_minus_backbone'])} | {fmt(r[f]['full_minus_dann'])} |")
        L += ["", "시드별 AUROC:", ""]
        for k, v in r["auroc_per_seed"].items():
            L.append(f"- {k}: " + ", ".join(f"s{s} {a:.3f}" for s, a in v.items()))
        L.append("")
    open(f"{R}/paper/notes/dann_results.md", "w").write("\n".join(L) + "\n")
    print("written paper/notes/dann_results.md")


if __name__ == "__main__":
    main()
