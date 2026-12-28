"""Revision (R2 comment 8): eICU-CRD held-out hospital analysis. Aggregates only.
  python rev_heldout_eval.py sel     -> design selection on D   (results/rev/eicu_heldout_sel_W.json)
  python rev_heldout_eval.py final [--base_tag W_base --gen_tag W_gen]  -> final models on H and D (results/rev/eicu_heldout_W.json)
Protocol: paper/notes/rev_eicu_heldout_prereg.md. Hospital-cluster bootstrap B=1000, RandomState(201), common resamples."""
import os, sys, json, argparse
import numpy as np
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
os.environ.setdefault("BOOT_JOBS", "16")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from eval_hallym import boot_idx
from link_eval import low_tertile
from bootstrap_par import boot_metric, boot_diff

R = T.ROOT
sp = json.load(open(f"{R}/results/rev/eicu_split.json"))
e = T.load("eicu_dyn"); low = low_tertile(e)
site = np.asarray(e["site"])
MASK = {"D": low & np.isin(site, sp["D"]), "H": low & np.isin(site, sp["H"])}
EPS = ["y24", "y48", "y168", "yhosp"]
B, SEED = 1000, 201


def ens(tag, seeds):
    return np.mean([np.load(f"{R}/results/preds/{tag}_s{s}.npz")["ext"] for s in seeds], 0)


def idx_for(part):
    cl = site[MASK[part]]
    return list(boot_idx(cl, B, np.random.RandomState(SEED)))


def ok_idx(idx, y):
    return [i for i in idx if 0 < y[i].sum() < len(i)]


def metrics(y, p):
    return [float(A(y, p)), float(AP(y, p)), float(y.sum() / p.sum())]


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def sel():
    D = "D"; m = MASK[D]; seeds = (2, 3, 4)
    designs = {f"t{int(t*100)}_h{h}": f"SELH_t{int(t*100)}_h{h}" for h in (189, 256) for t in (0.25, 0.5, 0.75, 1.0)}
    base = {f"h{h}": f"SELHb_h{h}" for h in (189, 256)}
    P = {k: ens(v, seeds) for k, v in {**designs, **base}.items()}
    per_seed = {k: [float(A(e["y24"][m], np.load(f"{R}/results/preds/{v}_s{s}.npz")["ext"][m][:, 0])) for s in seeds] for k, v in {**designs, **base}.items()}
    y = e["y24"][m]; idx = ok_idx(idx_for(D), y)
    out = {"split": "D", "n_hosp": len(sp["D"]), "n_samples": int(m.sum()), "events24": int(y.sum()), "seeds": list(seeds), "B": B, "designs": {}}
    cur = "t50_h256"
    for k, p in P.items():
        r = {"y24": metrics(y, p[m][:, 0]), "y48": metrics(e["y48"][m], p[m][:, 1]), "per_seed_auroc24": per_seed[k]}
        bs = boot_metric(A, y, p[m][:, 0], idx); r["auroc24_ci"] = ci(bs)
        if k in designs:
            d = boot_diff(A, y, p[m][:, 0], P[cur][m][:, 0], idx)
            r["auroc24_minus_current"] = [r["y24"][0] - out["designs"][cur]["y24"][0] if cur in out["designs"] else None, *ci(d)] if False else [float(A(y, p[m][:, 0]) - A(y, P[cur][m][:, 0])), *ci(d)]
            hb = base[f"h{k.split('_h')[1]}"]
            r["auroc24_minus_backbone_same_size"] = float(A(y, p[m][:, 0]) - A(y, P[f"h{k.split('_h')[1]}"][m][:, 0]))
            r["auprc24_minus_backbone_same_size"] = float(AP(y, p[m][:, 0]) - AP(y, P[f"h{k.split('_h')[1]}"][m][:, 0]))
        out["designs"][k] = r
    au = {k: out["designs"][k]["y24"][0] for k in designs}
    best = max(au, key=au.get)
    chosen = cur if au[best] - au[cur] <= 0.002 else best
    out.update(best=best, best_auroc24=au[best], current=cur, current_auroc24=au[cur], selected=chosen,
               rule="highest 3-seed-ensemble 24-h AUROC on D; keep current design (t50_h256) if within 0.002 of the highest")
    json.dump(out, open(f"{R}/results/rev/eicu_heldout_sel_W.json", "w"), indent=1)
    print(f"D: {int(m.sum())} samples, {len(sp['D'])} hospitals, {int(y.sum())} deaths within 24 h")
    print("design        AUROC24 [CI]            AUPRC24  O/E24  AUROC48  perseed  (design - current) (design - same-size backbone)")
    for k, r in out["designs"].items():
        d = r.get("auroc24_minus_current")
        print(f"{k:11s} {r['y24'][0]:.4f} [{r['auroc24_ci'][0]:.4f},{r['auroc24_ci'][1]:.4f}] {r['y24'][1]:.4f}  {r['y24'][2]:.2f}  {r['y48'][0]:.4f}  {np.round(r['per_seed_auroc24'], 4).tolist()}"
              + (f"  {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]  {r['auroc24_minus_backbone_same_size']:+.4f}" if d else ""))
    print("selected:", chosen, "(best", best, f"{au[best]:.4f}; current {au[cur]:.4f})")


def final(a):
    seeds = (2, 3, 4, 5, 6)
    M = {"base": a.base_tag, "gen": a.gen_tag, "thinE": "W_thinE", "propE": "W_propE", "thinEH": "W_thinEH", "propEH": "W_propEH"}
    P = {k: ens(v, seeds) for k, v in M.items()}
    pairs = [("propEH", "base"), ("thinEH", "base"), ("propEH", "gen"), ("thinEH", "gen"), ("propEH", "thinEH"),
             ("propE", "base"), ("thinE", "base"), ("propE", "gen"), ("thinE", "gen"), ("propE", "thinE"),
             ("propEH", "propE"), ("thinEH", "thinE")]
    out = {"models": M, "seeds": list(seeds), "B": B, "bootstrap_seed": SEED, "parts": {}}
    for part in ("H", "D"):
        m = MASK[part]; idx = idx_for(part)
        res = {"n_hosp": len(sp[part]), "n_samples": int(m.sum()), "events": {ep: int(e[ep][m].sum()) for ep in EPS}, "metrics": {}, "contrasts": {}}
        for j, ep in enumerate(EPS):
            y = e[ep][m]; ii = ok_idx(idx, y)
            res["metrics"][ep] = {k: metrics(y, P[k][m][:, j]) for k in M}
            for (x, z) in pairs:
                c = {}
                for nm, f in (("auroc", A), ("auprc", AP)):
                    d = boot_diff(f, y, P[x][m][:, j], P[z][m][:, j], ii)
                    c[nm] = [float(f(y, P[x][m][:, j]) - f(y, P[z][m][:, j])), *ci(d)]
                res["contrasts"][f"{ep}:{x}-{z}"] = c
        out["parts"][part] = res
        print(f"=== {part}: {int(m.sum())} samples, {len(sp[part])} hospitals")
        for ep in ("y24", "y48"):
            print(f" {ep} events {res['events'][ep]}  AUROC/AUPRC/O-E: " + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}/{v[2]:.2f}" for k, v in res["metrics"][ep].items()))
            for (x, z) in pairs:
                c = res["contrasts"][f"{ep}:{x}-{z}"]
                print(f"   {x}-{z}: AUROC {c['auroc'][0]:+.4f} [{c['auroc'][1]:+.4f},{c['auroc'][2]:+.4f}]  AUPRC {c['auprc'][0]:+.4f} [{c['auprc'][1]:+.4f},{c['auprc'][2]:+.4f}]")
    json.dump(out, open(f"{R}/results/rev/eicu_heldout_W.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--base_tag", default="W_base"); ap.add_argument("--gen_tag", default="W_gen")
    a = ap.parse_args()
    sel() if a.task == "sel" else final(a)
