"""Proxy-label experiment on eICU-CRD: apply the Hallym vital-sign death-time proxy rule where true death times are known.
Contrasts (rate-backbone, three-backbone) in AUROC under (a) true labels, all rows; (b) true labels, proxy-kept rows;
(c) proxy labels, proxy-kept rows; and (c)-(a). Low-testing eICU-CRD, 24-h horizon, hospital-cluster bootstrap B = 1000.
Usage (from src/): python proxy_label_eval.py -> results/proxy_label_W.json, paper/notes/proxy_label_results.md"""
import json
import os
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A
import train as T
from eval_hallym import boot_idx
from link_eval import low_tertile

R = T.ROOT
SEEDS = (2, 3, 4, 5, 6)
B, NDRAW = 1000, 50
QS = ((1.0, 0), (0.67, 0), (0.33, 0), (1.0, 6), (1.0, 12))   # (keep probability q, hours of vital records removed before death)
TAGS = {"backbone": "W_base", "rate": "W_thinE", "three": "W_propE"}
ROWS = ["(a) 참 라벨, 전체 행", "(b) 참 라벨, proxy 유지 행", "(c) proxy 라벨, proxy 유지 행", "(c)-(a)"]
COLS = ["backbone", "rate", "three", "rate-backbone", "three-backbone"]
G = {}  # shared (fork-inherited) data


def stay_proxy(sc, rs):
    """Proxy death time per dead stay (vector over G['dead'] stays). sc = (q, cut)."""
    q, cut = sc
    if q >= 1.0 and cut == 0:
        tl = G["last"]
    else:
        keep = (rs.rand(len(G["vh"])) < q) if q < 1.0 else np.ones(len(G["vh"]), bool)
        if cut:
            keep &= G["vh"] + 1.0 <= G["dtrue"][G["vs"]] - cut      # monitoring withdrawn in the last `cut` hours
        mx = np.full(len(G["last"]), -1.0)
        np.maximum.at(mx, G["vs"][keep], G["vh"][keep])
        tl = np.where(mx >= 0, np.minimum(mx + 1.0, G["dtrue"] - cut), np.nan)
    ok = ~np.isnan(tl) & (tl >= G["ds"] - 24)
    return np.where(ok, tl, G["ds"] + 12.0)


def row_labels(pdeath):
    """Per-row proxy keep mask and proxy y24 given per-stay proxy death times."""
    pr = G["true_death"].copy()  # alive rows: inf; dead rows w/o parquet info: true death
    has = G["si"] >= 0
    pr[has] = pdeath[G["si"][has]]
    keep = ~(G["dead"] & (pr <= G["L"]))
    yp = np.where(G["dead"], (pr - G["L"] <= 24), False).astype(int)
    return keep, yp


def summ(P, y, keep, yp, sel):
    """4x5 array [rows a,b,c,c-a] x [3 AUROCs, rate-bb, three-bb]; None if a label vector is single-class."""
    sk = sel[keep[sel]]
    ya, yb, yc = y[sel], y[sk], yp[sk]
    if any(v.min() == v.max() for v in (ya, yb, yc)):
        return None
    M = np.array([[A(yv, P[k][s]) for k in TAGS] for yv, s in ((ya, sel), (yb, sk), (yc, sk))])
    X = np.c_[M, M[:, 1] - M[:, 0], M[:, 2] - M[:, 0]]
    return np.vstack([X, X[2] - X[0]])


def one_boot(args):
    q, b, sel = args
    keep, yp = row_labels(stay_proxy(q, np.random.RandomState(1000 + b)))
    return summ(G["P"], G["y"], keep, yp, sel)


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    e = T.load("eicu_dyn")
    msk = low_tertile(e)
    y = e["y24"][msk].astype(int)
    stay, L = np.asarray(e["stay_id"])[msk], np.asarray(e["landmark"], float)[msk]
    te, ev = np.asarray(e["t_event"], float)[msk], np.asarray(e["event"])[msk]
    cl = np.asarray(e["site"])[msk]
    P = {k: np.mean([np.load(f"{R}/results/preds/{t}_s{s}.npz")["ext"][msk][:, 0] for s in SEEDS], 0) for k, t in TAGS.items()}
    d = pd.read_parquet(f"{R}/data/derived/eicu_deathtime.parquet").drop_duplicates("stay_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(d)), index=d.stay_id)
    si = pos.reindex(stay).fillna(-1).astype(int).values
    dead = ev == 1
    si[~dead] = -1
    vh = [np.asarray(v, float) for v in d.vital_hours]
    G.update(P=P, y=y, L=L, dead=dead, si=si, true_death=np.where(dead, L + te, np.inf),
             last=d.last_vital_h.astype(float).values, ds=d.day_start_h.astype(float).values,
             dtrue=d.death_h_true.astype(float).values,
             vh=np.concatenate(vh) if vh else np.zeros(0), vs=np.repeat(np.arange(len(d)), [len(v) for v in vh]))
    print(f"rows {len(y)}, dead rows {int(dead.sum())}, dead stays w/ parquet {int((si >= 0).sum())} rows, events24 {int(y.sum())}", flush=True)
    allrows = np.arange(len(y))
    idxs = [i for i in boot_idx(cl, B, np.random.RandomState(0))]
    nj = min(16, len(os.sched_getaffinity(0)) or 1)
    out = {"n_rows": int(len(y)), "n_events24_true": int(y.sum()), "scenarios": {}}
    for q in QS:
        nd = 1 if q[0] >= 1 else NDRAW
        pts, san = [], None
        for dd in range(nd):
            pdh = stay_proxy(q, np.random.RandomState(99000 + dd))
            keep, yp = row_labels(pdh)
            pts.append(summ(P, y, keep, yp, allrows))
            if dd == 0:
                dm = dead & (si >= 0)
                san = {"dead_rows": int(dm.sum()), "share_dead_rows_y24_changed": float((yp[dm] != y[dm]).mean()),
                       "rows_dropped": int((~keep).sum()), "share_rows_dropped": float((~keep).mean()),
                       "median_true_minus_proxy_death_h": float(np.median(G["dtrue"] - pdh)),
                       "n_dead_stays": int(len(pdh)), "n_events24_proxy": int(yp[keep].sum())}
        pt = np.mean(pts, 0)
        print(f"q={q} sanity {json.dumps(san)}", flush=True)
        with mp.get_context("fork").Pool(nj) as pool:
            res = pool.map(one_boot, [(q, b, s) for b, s in enumerate(idxs)], chunksize=max(1, B // (nj * 4)))
        res = [r for r in res if r is not None]
        bt = np.stack(res)
        print(f"q={q} done, valid resamples {len(res)}/{B}", flush=True)
        out["scenarios"][f"q={q[0]}, cut={q[1]}h"] = {"sanity": san, "valid_resamples": len(res), "rows": ROWS, "cols": COLS,
            "point": pt.tolist(), "ci": [[[ci(bt[:, r, c])][0] for c in range(5)] for r in range(4)]}
        print("   point (c):", dict(zip(COLS, np.round(pt[2], 4))), "(a):", dict(zip(COLS, np.round(pt[0], 4))), flush=True)
    json.dump(out, open(f"{R}/results/proxy_label_W.json", "w"), indent=1, default=float)
    write_md(out)


def write_md(out):
    L = ["# Proxy 사망시각 라벨 실험 (저검사 eICU-CRD, 24h, 병원 클러스터 부트스트랩 B=1000)", "",
         "Hallym과 같은 vital 기반 proxy 규칙을 사망시각이 알려진 eICU-CRD에 적용. 수치는 AUROC, 대비는 차이 (95% CI).",
         "q<1: 사망 stay의 vital 시간을 확률 q로 솎아냄 (점추정 = 50회 평균, 부트스트랩마다 새 추출).", ""]
    for q, s in out["scenarios"].items():
        sn = s["sanity"]
        L += [f"## q = {q}", "",
              f"사망 행 중 y24 변경 {sn['share_dead_rows_y24_changed']:.1%}, 제외 행 {sn['rows_dropped']} ({sn['share_rows_dropped']:.1%}), "
              f"사망 stay 중앙값 (참-proxy) = {sn['median_true_minus_proxy_death_h']:.1f} h, 유효 resample {s['valid_resamples']}", "",
              "| 라벨 | " + " | ".join(s["cols"]) + " |", "|---|" + "---|" * 5]
        for r, name in enumerate(s["rows"]):
            cells = []
            for c in range(5):
                p, (lo, hi) = s["point"][r][c], s["ci"][r][c]
                cells.append(f"{p:.3f}" if c < 3 and r < 3 else f"{p:+.3f} ({lo:+.3f}, {hi:+.3f})")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    os.makedirs(f"{R}/paper/notes", exist_ok=True)
    open(f"{R}/paper/notes/proxy_label_results.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
