import numpy as np
from sklearn.linear_model import LogisticRegression
from regime import VARS, VIT, refill

LAB = list(range(6, 16))
CAD_HOURLY = False
KEEP_ONE = True
PANEL = False
PANELS = [["bun", "na", "k", "cl", "ag"], ["ph", "be", "lactate"], ["wbc", "hb"]]
FREE_SLOPE = False
RAND_VITALS_FIXED = False
DOC = [VARS.index(v) for v in ["ne", "vaso", "fio2", "vent", "uo", "gcs"]]
BLK = 3


def _block_vit(x):
    N, T, _ = x.shape
    K = T // BLK
    v = x[:, :K * BLK, VIT].reshape(N, K, BLK, len(VIT))
    with np.errstate(all="ignore"):
        f = np.concatenate([np.nanmean(v, 2), np.nanmin(v, 2), np.nanmax(v, 2), v[:, :, -1]], -1)
    return f


class BlockAcuity:

    def fit(self, x, y, n=40000, seed=0):
        i = np.random.RandomState(seed).permutation(len(x))[:n]
        f = _block_vit(x[i])
        K = f.shape[1]
        f = f.reshape(-1, f.shape[-1])
        yy = np.repeat(y[i], K)
        ok = ~np.isnan(f).all(1)
        self.med = np.nanmedian(f[ok], 0)
        g = np.where(np.isnan(f[ok]), self.med, f[ok])
        self.mu, self.sd = g.mean(0), g.std(0) + 1e-6
        self.lr = LogisticRegression(max_iter=2000).fit((g - self.mu) / self.sd, yy[ok])
        return self

    def __call__(self, x):
        f = _block_vit(x)
        N, K, D = f.shape
        f = f.reshape(-1, D)
        none = np.isnan(f).all(1)
        g = np.where(np.isnan(f), self.med, f)
        a = self.lr.decision_function((g - self.mu) / self.sd)
        a[none] = np.nan
        return a.reshape(N, K)


def _block_measured(m):
    N, T, _ = m.shape
    K = T // BLK
    return m[:, :K * BLK].reshape(N, K, BLK, -1).max(2) > 0


def _fit_intercept(y, a, beta, iters=60):
    ybar = y.mean()
    lo, hi = -30.0, 30.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        p = 1 / (1 + np.exp(-np.clip(beta * a + mid, -40, 40)))
        lo, hi = (mid, hi) if p.mean() < ybar else (lo, mid)
    return (lo + hi) / 2


class Profile:
    def __init__(self, beta, alpha, rho, absent, n, beta_w=None, alpha_w=None, cad=None):
        self.beta, self.alpha, self.rho, self.absent, self.n = beta, alpha, rho, absent, n
        self.beta_w, self.alpha_w, self.cad = beta_w, alpha_w, cad

    def summary(self):
        lab = " ".join(f"{VARS[c]}:{self.alpha[c]:+.2f}" for c in LAB)
        doc = " ".join(f"{VARS[c]}:{self.rho[c]:.2f}" for c in DOC)
        return f"n={self.n} | lab intercepts {lab} | documentation rates {doc} | absent {[VARS[c] for c in self.absent]}"


def estimate(x, m, acu, beta=None, n=40000, seed=0):
    i = np.random.RandomState(seed).permutation(len(x))[:n]
    a = acu(x[i])
    bm = _block_measured(m[i])
    ok = ~np.isnan(a)
    C = len(VARS)
    b = np.zeros(C) if beta is None else beta.copy()
    al = np.zeros(C)
    for c in LAB:
        y = bm[..., c][ok].astype(float)
        aa = a[ok]
        if beta is None:
            lr = LogisticRegression(max_iter=1000).fit(aa[:, None], y)
            b[c], al[c] = lr.coef_[0, 0], lr.intercept_[0]
        else:
            al[c] = _fit_intercept(y, aa, b[c]) if y.sum() > 0 else -30.0
    win = m[i].max(1) > 0
    rho = win.mean(0)
    absent = [c for c in range(C) if c not in VIT and rho[c] == 0]
    with np.errstate(all="ignore"):
        aw = np.nanmean(a, 1)
    okw = ~np.isnan(aw)
    nb = ok.sum(1)
    bw = np.zeros(C) if beta is None else (getattr(beta, "beta_w", None) if False else None)
    bw = np.zeros(C)
    alw = np.zeros(C)
    cad = np.zeros(C)
    for c in LAB:
        tested = bm[..., c].sum(1) > 0
        yw, aa = tested[okw].astype(float), aw[okw]
        if beta is None:
            lr = LogisticRegression(max_iter=1000).fit(aa[:, None], yw)
            bw[c], alw[c] = lr.coef_[0, 0], lr.intercept_[0]
        cad[c] = (bm[..., c].sum(1)[tested] / np.maximum(nb[tested], 1)).mean() if tested.any() else 0.0
    prof = Profile(b, al, rho, absent, len(i), bw, alw, cad)
    mon = m[i][:, :, VIT].max(2) > 0
    dcad = np.zeros(C)
    for c in DOC:
        rec = m[i][:, :, c] > 0
        doc = rec.any(1)
        dcad[c] = (rec.sum(1)[doc] / np.maximum(mon.sum(1)[doc], 1)).mean() if doc.any() else 0.0
    prof.dcad = dcad
    vcad = np.zeros(C)
    for c in VIT:
        vcad[c] = (m[i][:, :, c] > 0).sum() / max(mon.sum(), 1)
    prof.vcad = vcad
    prof._aw, prof._tested = aw[okw], {c: (bm[..., c].sum(1) > 0)[okw] for c in LAB}
    return prof


def fit_window(tgt, dev):
    tgt.beta_w = dev.beta_w.copy()
    for c in LAB:
        y = tgt._tested[c].astype(float)
        if FREE_SLOPE and 20 <= y.sum() <= len(y) - 20:
            lr = LogisticRegression(max_iter=1000).fit(tgt._aw[:, None], y)
            tgt.beta_w[c], tgt.alpha_w[c] = lr.coef_[0, 0], lr.intercept_[0]
        else:
            tgt.alpha_w[c] = _fit_intercept(y, tgt._aw, tgt.beta_w[c]) if y.sum() > 0 else -30.0
    return tgt


def imagine_two(x, m, acu, dev, tgt, parts=("sel", "cad"), rng=None):
    rng = rng or np.random
    N, T, C = x.shape
    K = T // BLK
    raw = np.where(m > 0, x, np.nan).astype(np.float32)
    a = acu(x)
    with np.errstate(all="ignore"):
        aw = np.nan_to_num(np.nanmean(a, 1), nan=0.0)
    bm = _block_measured(m)
    keep = np.ones((N, T, C), bool)
    pu = {VARS.index(v): u for vs in PANELS for u in [rng.rand(N)] for v in vs} if PANEL else {}
    for c in LAB:
        kb = np.ones((N, K), bool)
        if "sel" in parts:
            pd_ = 1 / (1 + np.exp(-(dev.beta_w[c] * aw + dev.alpha_w[c])))
            pt_ = 1 / (1 + np.exp(-(tgt.beta_w[c] * aw + tgt.alpha_w[c])))
            u = pu[c] if c in pu else rng.rand(N)
            kw = u < np.clip(pt_ / np.maximum(pd_, 1e-6), 0, 1)
            kb &= kw[:, None]
        kb_sel = kb.copy()
        if "cad" in parts and dev.cad[c] > 0:
            r = min(1.0, tgt.cad[c] / dev.cad[c])
            kc = rng.rand(N, K) < r
            tested = bm[..., c]
            none = ~(kc & tested).any(1) & tested.any(1)
            if none.any() and KEEP_ONE:
                pick = np.array([rng.choice(np.where(tested[n])[0]) for n in np.where(none)[0]])
                kc[np.where(none)[0], pick] = True
            kb &= kc
        keep[:, :K * BLK, c] = np.repeat(kb, BLK, 1)
        if CAD_HOURLY and "cad" in parts and dev.cad[c] > 0:
            keep[:, :K * BLK, c] = np.repeat(kb_sel, BLK, 1) & (rng.rand(N, K * BLK) < min(1.0, tgt.cad[c] / dev.cad[c]))
    explicit = "explicit" in parts
    for c in DOC:
        if dev.rho[c] > 0:
            u = rng.rand(N, 1)
            if not explicit or "streams" in parts:
                keep[:, :, c] &= (u < min(1.0, tgt.rho[c] / dev.rho[c]))
        if "doccad" in parts and getattr(dev, "dcad", None) is not None and dev.dcad[c] > 0:
            r = min(1.0, tgt.dcad[c] / dev.dcad[c])
            rec = m[:, :, c] > 0
            kh = rng.rand(N, T) < r
            none = ~(kh & rec).any(1) & rec.any(1)
            for n in np.where(none)[0]:
                kh[n, rng.choice(np.where(rec[n])[0])] = True
            keep[:, :, c] &= kh | ~rec
    if "vitcad" in parts and getattr(dev, "vcad", None) is not None:
        for c in VIT:
            if dev.vcad[c] > 0 and tgt.vcad[c] < dev.vcad[c]:
                keep[:, :, c] &= rng.rand(N, T) < tgt.vcad[c] / dev.vcad[c]
    for c in (tgt.absent if not explicit or "absent" in parts else []):
        keep[:, :, c] = False
    raw = np.where(keep, raw, np.nan)
    xs, ms = refill(raw)
    first = np.cumsum(m > 0, 1) == 0
    carried_in = (m == 0) & ~np.isnan(x) & first
    fill = carried_in & keep.any(1, keepdims=True) & np.isnan(xs)
    xs = np.where(fill, x, xs)
    return xs.astype(np.float32), ms.astype(np.float32)


def imagine(x, m, acu, dev, tgt, mode="patch", rng=None):
    rng = rng or np.random
    N, T, C = x.shape
    K = T // BLK
    raw = np.where(m > 0, x, np.nan).astype(np.float32)
    a = acu(x)
    if mode == "seq":
        with np.errstate(all="ignore"):
            aw = np.nanmean(a, 1, keepdims=True)
        a = np.where(np.isnan(a), np.nan, np.repeat(aw, K, 1))
    if mode != "seq":
        aw = None
    a0 = np.nan_to_num(a, nan=0.0)
    keep = np.ones((N, T, C), bool)
    for c in LAB:
        pd_ = 1 / (1 + np.exp(-(dev.beta[c] * a0 + dev.alpha[c])))
        pt_ = 1 / (1 + np.exp(-(dev.beta[c] * a0 + tgt.alpha[c])))
        q = np.clip(pt_ / np.maximum(pd_, 1e-6), 0, 1)
        if mode == "patch":
            kb = rng.rand(N, K) < q
        else:
            aw0 = np.nan_to_num(aw[:, 0], nan=0.0)
            pdw = 1 / (1 + np.exp(-(dev.beta[c] * aw0 + dev.alpha[c])))
            ptw = 1 / (1 + np.exp(-(dev.beta[c] * aw0 + tgt.alpha[c])))
            qw = np.clip(ptw / np.maximum(pdw, 1e-6), 0, 1)
            kb = np.repeat((rng.rand(N) < qw)[:, None], K, 1)
        keep[:, :K * BLK, c] = np.repeat(kb, BLK, 1)
    for c in DOC:
        if dev.rho[c] > 0:
            qd = min(1.0, tgt.rho[c] / dev.rho[c])
            keep[:, :, c] &= (rng.rand(N, 1) < qd)
    for c in tgt.absent:
        keep[:, :, c] = False
    raw = np.where(keep, raw, np.nan)
    xs, ms = refill(raw)
    first = np.cumsum(m > 0, 1) == 0
    carried_in = (m == 0) & ~np.isnan(x) & first
    whole = keep.any(1, keepdims=True)
    fill = carried_in & whole & np.isnan(xs)
    xs = np.where(fill, x, xs)
    return xs.astype(np.float32), ms.astype(np.float32)


def pd_series(idx, val):
    import pandas as pd
    s = pd.Series(val, index=idx)
    return s[~s.index.duplicated()]


def is_sites(name):
    return all(p.split("@")[0].endswith(":sites") for p in name.split("+"))


def target_sites(name, min_n=500):
    if "+" in name:
        return [s for part in name.split("+") for s in target_sites(part, min_n)]
    import train as T
    name, _, period = name.partition("@")
    parts = name.split(":")
    e = T.load(parts[0])
    site = np.asarray(e["site"]).astype(str)
    keep = np.ones(len(site), bool)
    if period:
        pf = np.load(f"{T.ROOT}/data/hallym_period.npz", allow_pickle=True)
        yr = pd_series(pf["stay_id"], pf["year"]).reindex(e["stay_id"]).values
        keep = (yr < int(pf["cut"])) if period == "early" else (yr >= int(pf["cut"]))
        min_n = min(min_n, 200)
    if len(parts) == 3:
        import pandas as pd
        crit = [VARS.index(v) for v in ["lactate", "ph", "be", "ne", "uo", "gcs"]]
        hr = pd.Series(e["m"][:, :, crit].mean((1, 2))).groupby(site).transform("mean").values
        big = pd.Series(1, index=site).groupby(level=0).transform("size").values >= 200
        t = np.full(len(hr), None, object)
        t[big] = pd.qcut(pd.Series(hr[big]), 3, labels=["low", "mid", "high"]).values
        keep = t == parts[1]
    out = []
    for s in np.unique(site[keep]):
        i = keep & (site == s)
        if i.sum() >= min_n:
            out.append((e["x"][i], e["m"][i]))
    return out


def target_samples(name):
    import pandas as pd
    import train as T
    src, _, tert = name.partition(":")
    e = T.load(src)
    if not tert:
        return e["x"], e["m"]
    site = e["site"]
    crit = [VARS.index(v) for v in ["lactate", "ph", "be", "ne", "uo", "gcs"]]
    hr = pd.Series(e["m"][:, :, crit].mean((1, 2))).groupby(site).transform("mean").values
    big = pd.Series(1, index=site).groupby(level=0).transform("size").values >= 200
    t = np.full(len(hr), None, object)
    t[big] = pd.qcut(pd.Series(hr[big]), 3, labels=["low", "mid", "high"]).values
    i = np.where(t == tert)[0]
    return e["x"][i], e["m"][i]


def perturbed(dev, tgt, kind, rng):
    import copy
    p = copy.deepcopy(tgt)
    C = len(VARS)
    if kind == "random":
        p.alpha = dev.alpha + rng.uniform(-2.5, 0.0, C)
        if dev.alpha_w is not None:
            p.alpha_w = dev.alpha_w + rng.uniform(-2.5, 0.0, C)
            p.cad = dev.cad * rng.uniform(0.5, 1.0, C)
        if getattr(dev, "dcad", None) is not None:
            p.dcad = dev.dcad * rng.uniform(0.2, 1.0, C)
        if getattr(dev, "vcad", None) is not None:
            p.vcad = dev.vcad.copy() if RAND_VITALS_FIXED else dev.vcad * np.where(rng.rand(C) < 0.2, rng.uniform(0.1, 1.0, C), 1.0)
        p.rho = dev.rho * rng.uniform(0.3, 1.0, C)
        p.absent = [c for c in range(C) if c not in VIT and rng.rand() < 0.25]
    else:
        p.alpha = tgt.alpha + rng.normal(0, 0.5, C)
        p.rho = np.clip(tgt.rho * rng.uniform(0.7, 1.3, C), 0, 1)
        p.absent = [c for c in tgt.absent if rng.rand() < 0.8]
    return p


def imagine_mixed(x, m, acu, dev, tgt, mode="patch", scheme="mix", rng=None, chunk=2000, parts=None, tfrac=0.5):
    rng = rng or np.random
    xs, ms = np.empty_like(x), np.empty_like(m)
    for i in range(0, len(x), chunk):
        tg_i = tgt[rng.randint(len(tgt))] if isinstance(tgt, list) else tgt
        if scheme == "mix":
            pr = tg_i if rng.rand() < tfrac else perturbed(dev, tg_i, "random", rng)
        else:
            pr = perturbed(dev, tg_i, "jitter", rng)
        if parts:
            xs[i:i + chunk], ms[i:i + chunk] = imagine_two(x[i:i + chunk], m[i:i + chunk], acu, dev, pr, parts=parts, rng=rng)
        else:
            xs[i:i + chunk], ms[i:i + chunk] = imagine(x[i:i + chunk], m[i:i + chunk], acu, dev, pr, mode=mode, rng=rng)
    return xs, ms


def obs_rate(m):
    return (m > 0).mean((0, 1))


def imagine_naive(x, m, r_dev, r_tgt, rng=None):
    rng = rng or np.random
    N, T, C = x.shape
    q = np.clip(np.asarray(r_tgt) / np.maximum(np.asarray(r_dev), 1e-9), 0, 1)
    keep = rng.rand(N, T, C) < q[None, None, :]
    xs = np.where(keep, x, np.nan).astype(np.float32)
    ms = np.where(keep, m, 0).astype(np.float32)
    return xs, ms


def imagine_rate(x, m, r_dev, r_tgt, rng=None):
    rng = rng or np.random
    N, T, C = x.shape
    raw = np.where(m > 0, x, np.nan).astype(np.float32)
    q = np.clip(np.asarray(r_tgt) / np.maximum(np.asarray(r_dev), 1e-9), 0, 1)
    keep = rng.rand(N, T, C) < q[None, None, :]
    raw = np.where(keep, raw, np.nan)
    xs, ms = refill(raw)
    first = np.cumsum(m > 0, 1) == 0
    carried_in = (m == 0) & ~np.isnan(x) & first
    fill = carried_in & (q[None, None, :] > 0) & np.isnan(xs)
    xs = np.where(fill, x, xs)
    return xs.astype(np.float32), ms.astype(np.float32)
