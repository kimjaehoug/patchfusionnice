"""Temporal profile freeze at the Hallym hospitals (paper/notes/temporal_prereg.md): late-period patients only.
Usage: python temporal_eval.py  -> results/temporal_W.json, paper/notes/temporal_results.md"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
import train as T
from eval_hallym import frozen_preds, boot_idx
from bootstrap_par import boot_metric

R = T.ROOT
SEEDS = (2, 3, 4, 5)
B = 1000
OE = lambda y, p: float(y.mean() / p.mean())
CFG = {"data": "_dyn", "bs": 1024, "avail": True, "enc": {"dynpatch": True, "dyn_mode": "hard", "clean": True, "lstm_h": 256}}
THREE = {"scheme": "mix", "parts": ["sel", "cad", "vitcad", "doccad"], "fix_rand_vitals": True}
NEW = {"WTRaH": {"target": "hallym_dyn:sites", "simple": True},
       "WTFeH": {"target": "hallym_dyn:sites@early", **THREE},
       "WTReH": {"target": "hallym_dyn:sites@early", "simple": True}}
MODELS = {"backbone": "WXRbase", "three_all": "WXRfullH", "rate_all": "WTRaH", "three_early": "WTFeH", "rate_early": "WTReH"}
CONTRASTS = [("three_early", "backbone"), ("rate_early", "backbone"), ("three_early", "three_all"),
             ("rate_early", "rate_all"), ("three_early", "rate_early")]


def jobs():
    """job lines for the new models (same flags as the controlled ablations)."""
    out = []
    for tag, prof in NEW.items():
        for s in SEEDS:
            cfg = {**CFG, "profile": prof}
            out.append((f"{tag}_s{s}", s, cfg))
    return out


def register():
    p = f"{R}/results/runs_quick.jsonl"
    have = {json.loads(l)["tag"] for l in open(p) if l.strip()}
    with open(p, "a") as fh:
        for tag, s, cfg in jobs():
            if tag not in have and os.path.exists(f"{R}/results/preds/{tag}.pt"):
                fh.write(json.dumps({"tag": tag, "model": "hpf_noq", "seed": s, "cfg": cfg, "best_eps": [10]}) + "\n")


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    register()
    d = T.load("mimic_dyn")
    stats = T.fit_stats(d["x"])
    h = T.load("hallym_dyn")
    pf = np.load(f"{R}/data/hallym_period.npz", allow_pickle=True)
    yr = dict(zip(pf["stay_id"].tolist(), pf["year"].tolist()))
    late = np.array([yr[s] >= int(pf["cut"]) for s in h["stay_id"]])
    P = {k: np.mean([frozen_preds(f"{v}_s{s}", h, stats, "cpu")[late] for s in SEEDS], 0) for k, v in MODELS.items()}
    cl = h["subject_id"][late]
    out = {"cut": int(pf["cut"]), "n": int(late.sum())}
    for hz, j in (("24h", 0), ("48h", 1)):
        y = h[f"y{hz[:-1]}"][late]
        idx = [i for i in boot_idx(cl, B, np.random.RandomState(0)) if 0 < y[i].sum() < len(i)]
        out[hz] = {"events": int(y.sum())}
        for f, fn in (("auroc", A), ("auprc", AP), ("oe", OE)):
            if f == "oe" and hz != "24h":
                continue
            pt = {k: float(fn(y, p[:, j])) for k, p in P.items()}
            bm = {k: boot_metric(fn, y, p[:, j], idx) for k, p in P.items()}
            out[hz][f] = {"point": pt, **{f"{a}-{b}": [pt[a] - pt[b], *ci(bm[a] - bm[b])] for a, b in CONTRASTS}}
        print(hz, json.dumps({f: out[hz][f]["point"] for f in out[hz] if f != "events"}), flush=True)
    json.dump(out, open(f"{R}/results/temporal_W.json", "w"), indent=1)
    fmt = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
    L = ["# 시간적 프로파일 고정 (Hallym): 결과", "", "사전 등록: `paper/notes/temporal_prereg.md`. 원자료: `results/temporal_W.json`.", "",
         f"분할: ICU 수준 치료 시작 {out['cut']}년 1월 1일 이전 = 프로파일 전용, 이후 = 평가 전용 (평가 표본 {out['n']}).", ""]
    for hz in ("24h", "48h"):
        L += [f"## {hz} (사건 {out[hz]['events']})", "", "| 지표 | " + " | ".join(MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
        for f in [k for k in ("auroc", "auprc", "oe") if k in out[hz]]:
            L.append(f"| {f.upper()} | " + " | ".join(f"{out[hz][f]['point'][k]:.3f}" for k in MODELS) + " |")
        L += ["", "| 대비 | " + " | ".join(k.upper() for k in ("auroc", "auprc", "oe") if k in out[hz]) + " |", "|---" * 4 + "|"]
        for a, b in CONTRASTS:
            L.append(f"| {a} − {b} | " + " | ".join(fmt(out[hz][f][f"{a}-{b}"]) for f in ("auroc", "auprc", "oe") if f in out[hz]) + " |")
        L.append("")
    open(f"{R}/paper/notes/temporal_results.md", "w").write("\n".join(L) + "\n")
    print("written paper/notes/temporal_results.md")


if __name__ == "__main__":
    if os.environ.get("PRINT_JOBS"):
        for tag, s, cfg in jobs():
            print(tag, s, json.dumps(cfg))
    else:
        main()
