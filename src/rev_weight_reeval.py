import os
import sys
import json
import argparse
import subprocess
import numpy as np
import duckdb
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
import rev_eicu_checks as RC
from build_tensor import VARS
from eval_common import frozen_preds


def load(p):
    return {k: v for k, v in np.load(p, allow_pickle=True).items()}


def filled(a):
    return np.nan_to_num(a, nan=-9e9)


def rebuild(root, cohort_sql, long_sql):
    os.makedirs(f"{root}/data", exist_ok=True)
    duckdb.sql(f"COPY ({cohort_sql}) TO '{root}/data/eicu_cohort72.parquet' (FORMAT parquet)")
    duckdb.sql(f"COPY ({long_sql}) TO '{root}/data/eicu_long72.parquet' (FORMAT parquet)")
    subprocess.run([sys.executable, "build_dynamic.py", "eicu"], check=True, env={**os.environ, "PF_ROOT": root})
    return load(f"{root}/data/eicu_dyn_tensor.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--pops", nargs="+", default=["low", "all"])
    a = ap.parse_args()
    old_long = f"read_parquet('{T.ROOT}/data/eicu_long72.parquet')"
    new_long = f"read_parquet('{a.corrected}/data/eicu_long72.parquet')"
    coh = f"SELECT * FROM read_parquet('{T.ROOT}/data/eicu_cohort72.parquet') WHERE stay_id IN (SELECT stay_id FROM gone)"
    duckdb.sql(f"CREATE TABLE gone AS SELECT stay_id, hour FROM {old_long} WHERE var = 'ne' "
               f"EXCEPT SELECT stay_id, hour FROM {new_long} WHERE var = 'ne'")
    hours, stays = duckdb.sql("SELECT count(*), count(DISTINCT stay_id) FROM gone").fetchall()[0]
    keep = f"SELECT * FROM {old_long} WHERE stay_id IN (SELECT stay_id FROM gone)"
    before = rebuild(f"{a.work}/before", coh, keep)
    after = rebuild(f"{a.work}/after", coh, keep + " AND NOT (var = 'ne' AND (stay_id, hour) IN (SELECT (stay_id, hour) FROM gone))")
    o = load(f"{T.ROOT}/data/eicu_dyn_tensor.npz")
    pos = {(int(s), int(l)): i for i, (s, l) in enumerate(zip(o["stay_id"], o["landmark"]))}
    rows = np.array([pos[(int(s), int(l))] for s, l in zip(before["stay_id"], before["landmark"])])
    assert np.array_equal(filled(o["x"][rows]), filled(before["x"])) and np.array_equal(o["m"][rows], before["m"])
    assert np.array_equal(before["stay_id"], after["stay_id"]) and np.array_equal(before["landmark"], after["landmark"])
    diff = (filled(before["x"]) != filled(after["x"])) | (before["m"] != after["m"])
    sel = diff.any((1, 2))
    rows = rows[sel]
    after = {k: v[sel] for k, v in after.items() if k in o}
    e = {k: v for k, v in o.items() if k != "x"}
    e["site"] = np.asarray(o["site"]).astype(str)
    low = RC.tertile_labels(e)[0] == "low"
    m = o["m"].copy()
    m[rows] = after["m"]
    rate = float(np.abs(m[low].mean((0, 1)) - o["m"][low].mean((0, 1))).max())
    out = {"stays": int(stays), "stay_hours": int(hours), "changed_rows": int(len(rows)), "changed_rows_low": int(low[rows].sum()),
           "changed_inputs": [VARS[c] for c in np.where(diff.any((0, 1)))[0]], "max_recording_rate_change_low": rate}
    d = T.load("mimic_dyn")
    stats = T.fit_stats(d["x"])
    del d
    P0 = RC.load_preds(len(low))
    P1 = {}
    for k, tag in RC.MODELS.items():
        P1[k] = np.zeros((len(low), 4))
        for s in RC.SEEDS:
            p = np.load(f"{T.ROOT}/results/preds/{tag}_s{s}.npz")["ext"].astype(float).copy()
            p[rows] = frozen_preds(f"{tag}_s{s}", after, stats, torch.device("cpu"))
            P1[k] += p / len(RC.SEEDS)
    big = {"metric": 0.0, "difference": 0.0, "ci_limit": 0.0}
    for pop in a.pops:
        mask = low if pop == "low" else np.ones(len(low), bool)
        r0, r1 = (RC.block(e, P, e["site"], mask, RC.EPS, a.B) for P in (P0, P1))
        out[pop] = {"original": r0, "corrected": r1}
        for ep in RC.EPS:
            u, v = r0["eps"][ep], r1["eps"][ep]
            for k in RC.MODELS:
                for mt in ("auroc", "auprc", "oe"):
                    big["metric"] = max(big["metric"], abs(u["models"][k][mt] - v["models"][k][mt]))
            for dn in RC.DIFFS:
                for mt in ("auroc", "auprc"):
                    s, t = u["diffs"][dn][mt], v["diffs"][dn][mt]
                    big["difference"] = max(big["difference"], abs(s["est"] - t["est"]))
                    big["ci_limit"] = max(big["ci_limit"], abs(s["lo"] - t["lo"]), abs(s["hi"] - t["hi"]))
    out["largest_change"] = big
    os.makedirs(f"{T.ROOT}/results/rev", exist_ok=True)
    json.dump(out, open(f"{T.ROOT}/results/rev/weight_reeval_W.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("low", "all")}, indent=1))


if __name__ == "__main__":
    main()
