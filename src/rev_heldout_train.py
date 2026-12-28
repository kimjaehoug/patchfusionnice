"""Revision (Reviewer 2, comment 8): train.py with the eICU-CRD low-testing target profiles restricted to one half of the
hospitals. Usage: PF_SPLIT=D|H python rev_heldout_train.py <train.py arguments>.
Only obsprofile.target_sites is replaced (for the source 'eicu_dyn:low:sites'): the same code as the original, but only
hospitals listed in results/rev/eicu_split.json[PF_SPLIT] contribute a profile. Unlabeled records only; nothing else changes."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obsprofile as PR
import train as T

PART = os.environ["PF_SPLIT"]
HOSP = set(json.load(open(f"{T.ROOT}/results/rev/eicu_split.json"))[PART]) if PART in ("D", "H") else None
_orig = PR.target_sites


def target_sites(name, min_n=500):
    if name != "eicu_dyn:low:sites" or HOSP is None:
        return _orig(name, min_n)
    import pandas as pd
    e = T.load("eicu_dyn")
    site = np.asarray(e["site"]).astype(str)
    crit = [PR.VARS.index(v) for v in ["lactate", "ph", "be", "ne", "uo", "gcs"]]
    hr = pd.Series(e["m"][:, :, crit].mean((1, 2))).groupby(site).transform("mean").values
    big = pd.Series(1, index=site).groupby(level=0).transform("size").values >= 200
    t = np.full(len(hr), None, object)
    t[big] = pd.qcut(pd.Series(hr[big]), 3, labels=["low", "mid", "high"]).values
    keep = (t == "low") & np.isin(site, [str(h) for h in HOSP])
    out = []
    for s in np.unique(site[keep]):
        i = keep & (site == s)
        if i.sum() >= min_n:
            out.append((e["x"][i], e["m"][i]))
    print(f"[rev_heldout] split {PART}: {len(out)} hospital profiles (>= {min_n} samples)", flush=True)
    return out


PR.target_sites = target_sites
if __name__ == "__main__":
    T.main()
