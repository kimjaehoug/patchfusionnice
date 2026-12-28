"""A2 report: fill change of the completed feed (share of 48-h windows with >= 1 observed value, before vs after) -> results/rev/extract_completion_fill_W.json"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tensor import VARS
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = np.load(f"{ROOT}/data/hallym_dyn_tensor.npz", allow_pickle=True)
C = np.load(f"{ROOT}/data/hallym_cmp_dyn_tensor.npz", allow_pickle=True)
for k in ("stay_id", "landmark", "y24", "y48", "y168", "yhosp", "t_event", "subject_id"):
    assert np.array_equal(A[k], C[k]), k
site = A["site"].astype(str)
dead = A["yhosp"] == 1
fa, fc = (A["m"].sum(1) > 0), (C["m"].sum(1) > 0)                 # (N, 22) window has >= 1 observed value
obsA, obsC = A["m"].sum(1), C["m"].sum(1)
out = {"n_samples": int(len(site)), "n_stays": int(len(np.unique(A["stay_id"]))), "per_site": {}, "absent": {}, "changed_vars": {}}
LAB = ["bun", "lactate", "wbc", "hb", "na", "k", "cl", "ph", "be", "ag", "fio2"]
for s in ["ALL"] + sorted(np.unique(site)):
    i = np.ones(len(site), bool) if s == "ALL" else site == s
    r = {"n": int(i.sum()), "n_dead_stay_rows": int((i & dead).sum())}
    for v in LAB:
        j = VARS.index(v)
        r[v] = {"before": float(fa[i, j].mean()), "after": float(fc[i, j].mean()),
                "before_dead": float(fa[i & dead, j].mean()) if (i & dead).any() else None,
                "after_dead": float(fc[i & dead, j].mean()) if (i & dead).any() else None,
                "before_alive": float(fa[i & ~dead, j].mean()), "after_alive": float(fc[i & ~dead, j].mean()),
                "obs_hours_per_window_before": float(obsA[i, j].mean()), "obs_hours_per_window_after": float(obsC[i, j].mean())}
    out["per_site"][s] = r
    if s != "ALL":
        ab = [v for v in VARS if fa[i, VARS.index(v)].sum() == 0]; ac = [v for v in VARS if fc[i, VARS.index(v)].sum() == 0]
        out["absent"][s] = {"before": ab, "after": ac, "n_before": len(ab), "n_after": len(ac), "n_inputs": len(VARS)}
dx = np.abs(np.nan_to_num(A["x"]) - np.nan_to_num(C["x"])).sum((0, 1)); dm = np.abs(A["m"] - C["m"]).sum((0, 1))
out["changed_vars"] = {v: int(dm[j] > 0) for j, v in enumerate(VARS)}
out["mask_cells_added_by_var"] = {v: int(((C["m"] > A["m"]).sum((0, 1)))[j]) for j, v in enumerate(VARS) if dm[j] > 0}
out["mask_cells_removed"] = int((C["m"] < A["m"]).sum())
json.dump(out, open(f"{ROOT}/results/rev/extract_completion_fill_W.json", "w"), indent=1)
rows = []
for s, r in out["per_site"].items():
    rows.append(pd.Series({v: f"{r[v]['before']:.3f}>{r[v]['after']:.3f}" for v in LAB}, name=s))
print(pd.DataFrame(rows).to_string())
print({s: (a["n_before"], a["n_after"]) for s, a in out["absent"].items()}, out["absent"])
print(out["mask_cells_added_by_var"], out["mask_cells_removed"])
print({v: (round(out["per_site"]["ALL"][v]["before_dead"],3), round(out["per_site"]["ALL"][v]["after_dead"],3), round(out["per_site"]["ALL"][v]["before_alive"],3), round(out["per_site"]["ALL"][v]["after_alive"],3)) for v in LAB})
