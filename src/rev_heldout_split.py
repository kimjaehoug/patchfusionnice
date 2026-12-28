"""Design (D) / held-out (H) split of the 89 low-testing eICU-CRD hospitals, Online Resource 1, Section S28.
Low-tertile hospitals sorted by (number of samples, id); adjacent pairs; RandomState(2027).randint(2) per pair (0: first to D);
the unpaired largest hospital by one more draw. Run before any S28 training.

Usage (from src/): python rev_heldout_split.py  -> results/rev/eicu_split.json (git-ignored)"""
import json
import os
import numpy as np
import train as T
from link_eval import low_tertile

e = T.load("eicu_dyn")
low = low_tertile(e)
site = e["site"][low]
ids, cnt = np.unique(site, return_counts=True)
order = np.lexsort((ids, cnt))                            # by size, then id
ids, cnt = ids[order], cnt[order]
rs = np.random.RandomState(2027)
D, H = [], []
n = len(ids)
for k in range(0, n - 1, 2):
    a, b = ids[k], ids[k + 1]
    if rs.randint(2) == 0:
        D.append(a); H.append(b)
    else:
        D.append(b); H.append(a)
if n % 2:
    (D if rs.randint(2) == 0 else H).append(ids[-1])
sz = dict(zip(ids, cnt))
out = {"D": sorted(int(i) for i in D), "H": sorted(int(i) for i in H), "n_D": len(D), "n_H": len(H),
       "samples_D": int(sum(sz[i] for i in D)), "samples_H": int(sum(sz[i] for i in H)),
       "hosp_ge500_D": int(sum(sz[i] >= 500 for i in D)), "hosp_ge500_H": int(sum(sz[i] >= 500 for i in H))}
for nm, S in (("D", D), ("H", H)):
    m = np.isin(e["site"], S) & low
    out[f"deaths24_{nm}"] = int(e["y24"][m].sum())
    out[f"deaths48_{nm}"] = int(e["y48"][m].sum())
    out[f"deathshosp_{nm}"] = int(e["yhosp"][m].sum())
os.makedirs(f"{T.ROOT}/results/rev", exist_ok=True)
path = f"{T.ROOT}/results/rev/eicu_split.json"
if os.path.exists(path):
    raise SystemExit(f"{path} exists; not overwritten")
json.dump(out, open(path, "w"), indent=1)
print({k: v for k, v in out.items() if k not in ("D", "H")})
