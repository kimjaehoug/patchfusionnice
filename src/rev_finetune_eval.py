"""Revision analysis 10a (fine-tuning on k labelled Hallym patients). Protocol: paper/notes/rev_finetune_prereg.md (fixed before running).
Local CPU only. Frozen encoder output is cached once (exact: eval-mode encoder, only head / last block are updated).
Writes results/rev/finetune_W.json (aggregates only) and the tables of paper/notes/rev_finetune.md.
Usage: python rev_finetune_eval.py [--R 50] [--ks 50,100,200,400] [--nproc 24] [--tag full]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import copy
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
import models as M
from eval_hallym import frozen_preds
from rev_baselines import fit_recal, logit
from rev_main_eval import death_time_construction

ROOT = T.ROOT
REV = f"{ROOT}/results/rev"
SEEDS = (2, 3, 4, 5, 6)
TAGS = {"bb": "W_base", "rl": "W_thinH"}
CACHE = "/tmp/claude-1001/-home-jbnu/165ef764-4028-4fb0-a653-eb1b5306aa65/scratchpad/ft_feat_cache.npz"
LR, WD, EPOCHS, BS = 1e-4, 1e-4, 20, 64
T0 = time.time()
G = {}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def head_logits(head, pooled):
    B = pooled.shape[0]
    lg = head.out(pooled).view(B, head.n_int, 3)
    neg = torch.zeros_like(lg)
    neg[:, -1, 2] = -1e4
    return lg + neg


def cif(lg):
    return M.cr_probs(lg)[1][:, :2]                         # cumulative incidence of death at 24 h, 48 h


# ----------------------------------------------------------------------------------------------- features
def build_features(h):
    """per (group, seed): loaded model, input to enc.blocks[1] (zin, N,K,d) and pooled encoder output (N,d)."""
    d = T.load("mimic_dyn")
    st = T.fit_stats(d["x"]); del d
    dev = torch.device("cpu")
    torch.set_num_threads(16)
    feats = {}
    for g, tag in TAGS.items():
        for s in SEEDS:
            name = f"{tag}_s{s}"
            runs = {}
            for fn in ("runs.jsonl", "runs_quick.jsonl"):
                for l in open(f"{ROOT}/results/{fn}"):
                    r = json.loads(l); runs[r["tag"]] = r
            cfg = json.loads(json.dumps(runs[name]["cfg"]))
            cfg.setdefault("enc", {}).setdefault("T", 48)
            T.AVAIL = True
            cfg["enc"]["in_dim"] = 88
            model = T.build("hpf_noq", cfg)
            model.load_state_dict(torch.load(f"{ROOT}/results/preds/{name}.pt", map_location="cpu"), strict=True)
            model.eval()
            X = T.tensors(h, np.arange(len(h["y24"])), st, dev)[0]
            cap = {}
            hk = model.enc.blocks[1].register_forward_pre_hook(lambda m, a: cap.__setitem__("z", a[0].detach()))
            zin, zp = [], []
            with torch.no_grad():
                for i in range(0, len(X), 1024):
                    z = model.enc(X[i:i + 1024])
                    zin.append(cap["z"]); zp.append(z.mean(1))
            hk.remove()
            feats[(g, s)] = (torch.cat(zin), torch.cat(zp))
            log("features", name, tuple(feats[(g, s)][0].shape))
    np.savez(CACHE, **{f"{g}_{s}_zin": v[0].numpy() for (g, s), v in feats.items()}, **{f"{g}_{s}_zp": v[1].numpy() for (g, s), v in feats.items()})
    return feats


def load_models(feats_ok=True):
    runs = {}
    for fn in ("runs.jsonl", "runs_quick.jsonl"):
        for l in open(f"{ROOT}/results/{fn}"):
            r = json.loads(l); runs[r["tag"]] = r
    mods = {}
    for g, tag in TAGS.items():
        for s in SEEDS:
            cfg = json.loads(json.dumps(runs[f"{tag}_s{s}"]["cfg"]))
            cfg.setdefault("enc", {}).setdefault("T", 48)
            T.AVAIL = True
            cfg["enc"]["in_dim"] = 88
            model = T.build("hpf_noq", cfg)
            model.load_state_dict(torch.load(f"{ROOT}/results/preds/{tag}_s{s}.pt", map_location="cpu"), strict=True)
            mods[(g, s)] = (model.head.eval(), model.enc.blocks[1].eval())
    return mods


# ----------------------------------------------------------------------------------------------- fine-tuning
def block_pooled(blk, zin, K):
    pos = torch.arange(K, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(zin), 2048):
            out.append(blk(zin[i:i + 2048], pos, None).mean(1))
    return torch.cat(out)


def finetune_predict(g, s, variant, tr, te, interval, etype, gen_seed):
    """returns cumulative incidence (24 h, 48 h) on rows `te` after fine-tuning on rows `tr`."""
    head0, blk0 = G["mods"][(g, s)]
    zin, zp = G["zin"][(g, s)], G["zp"][(g, s)]
    K = zin.shape[1]
    head = copy.deepcopy(head0)
    blk = copy.deepcopy(blk0) if variant == "hb" else None
    params = list(head.parameters()) + (list(blk.parameters()) if blk is not None else [])
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(gen_seed)
    trt = torch.as_tensor(tr)
    iv, et = torch.as_tensor(interval), torch.as_tensor(etype)
    pos = torch.arange(K, dtype=torch.float32)
    for ep in range(EPOCHS):
        head.train()
        if blk is not None:
            blk.train()
        perm = trt[torch.randperm(len(trt), generator=gen)]
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            pooled = blk(zin[b], pos, None).mean(1) if blk is not None else zp[b]
            loss = M.cr_nll(head_logits(head, pooled), iv[b], et[b], death_weight=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        pooled = block_pooled(blk.eval(), zin[te], K) if blk is not None else zp[te]
        return cif(head_logits(head, pooled)).numpy()


# ----------------------------------------------------------------------------------------------- one repetition
def metr(y, p):
    return [float(A(y, p)), float(AP(y, p)), float(y.sum() / p.sum())]


def one_rep(job):
    k, rep, tr_mask_rows, td, gen_base = job
    h = G["h"]
    tr = np.where(tr_mask_rows)[0]
    te = np.where(~tr_mask_rows)[0]
    L = G["L"]
    y = {"y24": np.where(np.isnan(td), 0, ((td > L) & (td <= L + 24)).astype(int)),
         "y48": np.where(np.isnan(td), 0, ((td > L) & (td <= L + 48)).astype(int))}
    dead = h["yhosp"] == 1
    t_ev = np.where(dead, td - L, h["t_event"]).astype(float)
    etype = np.where(dead, 1, h["event"]).astype(np.int64)
    interval = np.digitize(t_ev, T.CUTS, right=True).astype(np.int64)
    ok = {ep: (y[ep][tr].min() != y[ep][tr].max()) and (y[ep][te].min() != y[ep][te].max()) for ep in y}
    res = {ep: None for ep in y}
    if not any(ok.values()):
        return k, rep, res
    P = {}
    P["bb_frozen"], P["rl_frozen"] = G["PF"]["bb"][te], G["PF"]["rl"][te]
    for g in ("bb", "rl"):
        for var in ("head", "hb"):
            ps = [finetune_predict(g, s, var, tr, te, interval, etype, gen_base + 7 * s) for s in SEEDS]
            P[f"{g}_ft_{var}"] = np.mean(ps, 0)
    for j, ep in enumerate(("y24", "y48")):
        if not ok[ep]:
            continue
        r = {m: metr(y[ep][te], P[m][:, j]) for m in P}
        lp = logit(G["PF"]["bb"][:, j])
        for nm, sl in (("recal_ab", True), ("recal_a", False)):
            a, b = fit_recal(y[ep][tr].astype(float), lp[tr], sl)
            r[f"bb_{nm}"] = metr(y[ep][te], 1 / (1 + np.exp(-(a + b * lp[te]))))
        res[ep] = r
    return k, rep, res


# ----------------------------------------------------------------------------------------------- aggregation
def ci(v):
    v = np.asarray(v, float)
    return [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 3


METH = ["bb_frozen", "bb_recal_ab", "bb_recal_a", "bb_ft_head", "bb_ft_hb", "rl_frozen", "rl_ft_head", "rl_ft_hb"]
MN = ["auroc", "auprc", "oe"]


def aggregate(results, ks):
    out = {}
    for ep in ("y24", "y48"):
        out[ep] = {}
        for k in ks:
            reps = [r[2][ep] for r in results if r[0] == k and r[2][ep] is not None]
            skipped = sum(1 for r in results if r[0] == k) - len(reps)
            D = {m: np.array([rp[m] for rp in reps]) for m in METH}        # (n, 3)
            e = {"used": len(reps), "skipped": skipped, "models": {}, "diff_vs_rate_frozen": {}, "diff_vs_backbone_frozen": {}, "share_beats_rate_frozen": {}}
            for m in METH:
                e["models"][m] = {mn: ci(D[m][:, i]) for i, mn in enumerate(MN)}
                for ref, key in (("rl_frozen", "diff_vs_rate_frozen"), ("bb_frozen", "diff_vs_backbone_frozen")):
                    if m != ref:
                        e[key][m] = {mn: ci(D[m][:, i] - D[ref][:, i]) for i, mn in enumerate(MN[:2])}
                        e[key][m]["abs_log_oe"] = ci(np.abs(np.log(D[m][:, 2])) - np.abs(np.log(D[ref][:, 2])))
                if m != "rl_frozen":
                    e["share_beats_rate_frozen"][m] = {
                        "auroc": float(np.mean(D[m][:, 0] > D["rl_frozen"][:, 0])), "auprc": float(np.mean(D[m][:, 1] > D["rl_frozen"][:, 1])),
                        "abs_log_oe_smaller": float(np.mean(np.abs(np.log(D[m][:, 2])) < np.abs(np.log(D["rl_frozen"][:, 2]))))}
            out[ep][str(k)] = e
    return out


def tables(agg, ks):
    f = lambda c, d=3: f"{c[0]:.{d}f} [{c[1]:.{d}f}, {c[2]:.{d}f}]"
    L = []
    for ep, hh in (("y24", "24-h"), ("y48", "48-h")):
        for k in ks:
            e = agg[ep][str(k)]
            L += [f"### {hh} mortality, k = {k} labelled patients ({e['used']} repetitions used, {e['skipped']} skipped)", "",
                  "| method | AUROC | AUPRC | O/E | dAUROC vs rate frozen | dAUROC vs backbone frozen | P(AUROC > rate frozen) | P(AUPRC > rate frozen) |", "|---|---|---|---|---|---|---|---|"]
            for m in METH:
                mm = e["models"][m]
                d1 = f(e["diff_vs_rate_frozen"][m]["auroc"]) if m in e["diff_vs_rate_frozen"] else "-"
                d2 = f(e["diff_vs_backbone_frozen"][m]["auroc"]) if m in e["diff_vs_backbone_frozen"] else "-"
                s1 = e["share_beats_rate_frozen"].get(m)
                L.append(f"| {m} | {f(mm['auroc'])} | {f(mm['auprc'])} | {f(mm['oe'], 2)} | {d1} | {d2} | {s1['auroc']:.2f} | {s1['auprc']:.2f} |" if s1 else
                         f"| {m} | {f(mm['auroc'])} | {f(mm['auprc'])} | {f(mm['oe'], 2)} | - | {d2} | - | - |")
            L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--ks", default="50,100,200,400")
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    h = T.load("hallym_dyn")
    log("Hallym rows", len(h["y24"]), "patients", len(np.unique(h["subject_id"])))
    if os.path.exists(CACHE):
        c = np.load(CACHE)
        feats = {(g, s): (torch.from_numpy(c[f"{g}_{s}_zin"]), torch.from_numpy(c[f"{g}_{s}_zp"])) for g in TAGS for s in SEEDS}
        log("features loaded from cache")
    else:
        feats = build_features(h)
    mods = load_models()
    torch.set_num_threads(1)
    # frozen predictions from cached features + sanity against hallym_W_preds.npz
    PF, sanity = {}, {}
    ref = dict(np.load(f"{ROOT}/results/hallym_W_preds.npz"))
    for g, tag in TAGS.items():
        with torch.no_grad():
            PF[g] = np.mean([cif(head_logits(mods[(g, s)][0], feats[(g, s)][1])).numpy() for s in SEEDS], 0)
        sanity[tag] = float(np.abs(PF[g] - ref[tag][:, :2]).max())
    log("sanity max abs diff", sanity)
    if max(sanity.values()) >= 1e-4:
        raise SystemExit("sanity failed")
    # death-time machinery (as rev_main_eval.hallym_part)
    lo_h, hi_h, dinfo = death_time_construction(h)
    L = h["landmark"].astype(float)
    sid = h["stay_id"].astype(str)
    pos_ok = pd.Index(lo_h.index).get_indexer(sid)
    lo_a, hi_a = lo_h.values, hi_h.values
    td_def = np.where(h["yhosp"] == 1, L + h["t_event"], np.nan)
    miss = (h["yhosp"] == 1) & (pos_ok < 0)
    pc = np.maximum(pos_ok, 0)
    rs_u = np.random.RandomState(302)

    def draw_td():
        U = rs_u.rand(len(lo_a))
        td = np.where(pos_ok >= 0, lo_a[pc] + U[pc] * (hi_a - lo_a)[pc], np.nan)
        return np.where(miss, td_def, td)

    u, inv = np.unique(np.asarray(h["subject_id"]).astype(str), return_inverse=True)
    NP = len(u)
    rs = np.random.RandomState(301)
    jobs = []
    for k in ks:
        for rep in range(a.R):
            sel = rs.choice(NP, k, replace=False)
            m = np.zeros(NP, bool); m[sel] = True
            jobs.append((k, rep, m[inv], draw_td(), 100000 * k + 1000 * rep))
    jobs = jobs[::-1]                                   # submission order only (largest k first, load balance); results unaffected
    G.update(h=h, L=L, PF=PF, mods=mods, zin={x: v[0] for x, v in feats.items()}, zp={x: v[1] for x, v in feats.items()})
    log("jobs", len(jobs), "death-time info", dinfo)
    with ProcessPoolExecutor(a.nproc, mp_context=mp.get_context("fork")) as ex:
        results = []
        for i, r in enumerate(ex.map(one_rep, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 10 == 0:
                log(f"{i + 1}/{len(jobs)} done")
    agg = aggregate(results, ks)
    out = {"settings": {"ks": ks, "R": a.R, "sampling_seed": "RandomState(301) sequential", "death_time_seed": "RandomState(302) per repetition",
                        "recipe": f"Adam lr {LR}, wd {WD}, {EPOCHS} epochs, batch {BS}, CR NLL, variants head / head+blocks.1, 5-seed ensemble",
                        "methods": METH, "sanity_frozen_vs_saved": sanity, "death_time": dinfo, "n_patients": int(NP)},
           "results": agg, "runtime_s": time.time() - T0}
    path = f"{REV}/finetune_W.json" if a.tag == "full" else f"{REV}/finetune_W_{a.tag}.json"
    json.dump(out, open(path, "w"), indent=1, default=float)
    tp = f"{ROOT}/paper/notes/rev_finetune_tables{'' if a.tag == 'full' else '_' + a.tag}.md"
    open(tp, "w").write(tables(agg, ks))
    log("written", path, tp)


if __name__ == "__main__":
    main()
