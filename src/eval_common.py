import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T

ROOT = T.ROOT


def frozen_preds(tag, ext, stats, dev):
    runs = {}
    for fn in ("runs.jsonl", "runs_quick.jsonl"):
        if os.path.exists(f"{ROOT}/results/{fn}"):
            for l in open(f"{ROOT}/results/{fn}"):
                r = json.loads(l)
                runs[r["tag"]] = r
    r = runs[tag]
    cfg = json.loads(json.dumps(r["cfg"]))
    if str(cfg.get("data", "")).startswith("_dyn"):
        cfg.setdefault("enc", {}).setdefault("T", {"_dyn": 48, "_dyn7d": 168}[cfg["data"]])
    T.AVAIL = bool(cfg.get("avail", False)) or bool(cfg.get("regime"))
    if T.AVAIL:
        cfg.setdefault("enc", {})["in_dim"] = 88
    model = T.build(r["model"], cfg).to(dev)
    sd = torch.load(f"{ROOT}/results/preds/{tag}.pt", map_location=dev)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  [{tag}] missing={missing[:4]} unexpected={unexpected[:4]}")
    X = T.tensors(ext, np.arange(len(ext["stay_id"])), stats, dev)[0]
    return T.predict(r["model"], model, X).reshape(len(X), -1)


def boot_idx(groups, B, rs):
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(u))]
    for _ in range(B):
        pick = rs.randint(0, len(u), len(u))
        yield np.concatenate([members[k] for k in pick])
