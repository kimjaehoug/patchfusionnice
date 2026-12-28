"""Revision (R2 comment 10b): backbone without mask and availability channels.
Input layout (train.tensors): [v 0:22 | dv 22:44 | m 44:66 | avail 66:88]. install() wraps train.tensors so that columns 44:88 are zero
(a constant input column contributes nothing to Linear(88, d); layout and in_dim unchanged)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T

CH = slice(44, 88)
_ORIG = T.tensors


def tensors_nm(d, idx, stats, dev, xm=None, desc=None):
    out = _ORIG(d, idx, stats, dev, xm=xm, desc=desc)
    out[0][..., CH] = 0.0
    return out


def install():
    T.tensors = tensors_nm


def uninstall():
    T.tensors = _ORIG


def load_rate_profile(path):
    """Replace PR.target_sites / PR.obs_rate for 'hallym_dyn:sites' by a precomputed per-hospital hourly-rate file (aggregate only)."""
    import json
    import obsprofile as PR
    rates = [np.asarray(r, dtype=np.float64) for r in json.load(open(path))["rates"]]

    class _R(np.ndarray):
        pass

    _ts, _or = PR.target_sites, PR.obs_rate

    def target_sites(name, min_n=500):
        if name == "hallym_dyn:sites":
            return [(None, r.view(_R)) for r in rates]
        return _ts(name, min_n)

    def obs_rate(m):
        return np.asarray(m) if isinstance(m, _R) else _or(m)

    PR.target_sites, PR.obs_rate = target_sites, obs_rate
