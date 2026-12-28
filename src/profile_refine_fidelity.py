"""Label-free choice of a refined three-scale profile (paper/notes/profile_refine_prereg.md): C2ST fidelity of
development windows re-observed by the current profile and variants V1 (free slope), V2 (panels), V3 (both), against
real target windows. Features and classifier exactly as Supplementary S5 (c2st_fidelity.py).
Usage: python profile_refine_fidelity.py  -> results/profile_refine_fidelity.json"""
import json
import warnings
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
import train as T
import obsprofile as PR
from regime import VARS

rng = np.random.RandomState(0)
d = T.load("mimic_dyn"); i = rng.permutation(len(d["x"]))[:40000]
acu = PR.BlockAcuity().fit(d["x"][i], d["yhosp"][i]); dv = PR.estimate(d["x"][i], d["m"][i], acu)
pool = rng.permutation(np.setdiff1d(np.arange(len(d["x"])), i))
r_dev = PR.obs_rate(d["m"][i])
src = open(f"{T.ROOT}/src/c2st_fidelity.py").read()
exec(src[src.index("def feats"):src.index("out = {}")])          # feats() and c2st() exactly as Supplementary S5
PARTS = ["sel", "cad", "vitcad", "doccad"]
VARIANTS = {"current": (False, False), "V1_free_slope": (True, False), "V2_panels": (False, True), "V3_both": (True, True)}

out = {}
for tname in ("hallym_dyn:sites", "eicu_dyn:low:sites"):
    sites = PR.target_sites(tname)
    r_t = PR.obs_rate(np.concatenate([sm for _, sm in sites]))
    keep = np.where(r_t <= r_dev * 1.05)[0]
    nt = sum(len(sx) for sx, _ in sites); cap = min(1.0, 8000 / nt)
    real = []
    gen = {k: [] for k in ["rate_level", *VARIANTS]}
    ptr = 0
    for sx, sm in sites:
        k = max(1, int(round(len(sx) * cap)))
        ri = rng.permutation(len(sx))[:k]
        real.append(feats(sx[ri], sm[ri], keep)[1])
        di = pool[ptr:ptr + k]; ptr += k
        xd, md = d["x"][di], d["m"][di]
        gen["rate_level"].append(feats(*PR.imagine_rate(xd, md, r_dev, PR.obs_rate(sm), rng), keep)[1])
        for v, (fs, pn) in VARIANTS.items():
            PR.FREE_SLOPE, PR.PANEL = fs, pn
            tp = PR.fit_window(PR.estimate(sx, sm, acu, beta=dv.beta), dv)
            gen[v].append(feats(*PR.imagine_two(xd, md, acu, dv, tp, parts=PARTS, rng=np.random.RandomState(ptr)), keep)[1])
        PR.FREE_SLOPE, PR.PANEL = False, False
    R = np.concatenate(real)
    res = {"n_real": int(len(R)), "hospitals": len(sites)}
    for g, fa in gen.items():
        v = [c2st(R, np.concatenate(fa), s) for s in (0, 1, 2)]
        res[g] = {"c2st": v, "mean": float(np.mean(v))}
        print(f"[{tname}] {g:14s} C2ST AUROC {np.mean(v):.4f} (sd {np.std(v):.4f})", flush=True)
    cand = {k: res[k]["mean"] for k in VARIANTS}
    res["chosen"] = min(cand, key=cand.get)
    print(f"[{tname}] chosen: {res['chosen']}", flush=True)
    out[tname] = res
json.dump(out, open(f"{T.ROOT}/results/profile_refine_fidelity.json", "w"), indent=1)
print("written results/profile_refine_fidelity.json")
