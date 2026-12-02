"""Shared helpers: load the challenge instances and evaluate portfolios on the harvest history.

Data model
----------
sup : DataFrame indexed by supplier id "<ibge_code>-<crop>" (the `suppliers` sheet)
dev : DataFrame ids x years (1990-2024), relative yield deviation from trend (NaN = no data)

A supplier has a loss50 in a year when dev < THR (-0.5): its yield is under half of the trend.
A portfolio (basket) fails in a year according to `mode`:
  "total"    : mean deviation of the basket < THR           (used for L50 on the slides)
  "share"    : >= SHARE of the basket's suppliers are in loss50
  "any_crop" : some crop's sub-basket has mean deviation < THR
L50 of a basket = number of the 35 historical years in which it fails.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = {"small": "instance_small.xlsx", "medium": "instance_medium.xlsx", "full": "full_database.xlsx"}
CROPS = ["beans", "maize", "cassava"]
THR = -0.5
SHARE = 0.5


def load_instance(name):
    """Return (info, quotas, sup, dev) for 'small' | 'medium' | 'full'."""
    path = DATA / FILES[name]
    info = pd.read_excel(path, sheet_name="info", header=None)
    sup = pd.read_excel(path, sheet_name="suppliers", dtype={"ibge_code": str}).set_index("id")
    dev = pd.read_excel(path, sheet_name="relative_deviation").set_index("id")
    dev.columns = dev.columns.astype(int)
    dev = dev.loc[sup.index]
    q = info.set_index(0)[1]
    quotas = {c: int(q[c]) for c in CROPS if c in q.index}
    return info, quotas, sup, dev


def failure_matrix(dev, thr=THR):
    """1.0 where dev < thr (loss50), 0.0 where dev >= thr, NaN where dev is NaN."""
    return (dev < thr).astype(float).where(dev.notna())


def covariance(X, min_periods=5):
    """Sample covariance between the rows of X (suppliers x years), pairwise-complete years; NaN -> 0."""
    return np.nan_to_num(pd.DataFrame(np.asarray(X, float).T).cov(min_periods=min_periods).to_numpy())


def enumerate_feasible(crop_of, quotas):
    """Every basket with exactly quotas[c] suppliers of each crop c, as 0/1 rows (n_baskets x n)."""
    crop_of = np.asarray(crop_of)
    combos = [list(itertools.combinations(np.flatnonzero(crop_of == c), k)) for c, k in quotas.items()]
    xs = np.zeros((int(np.prod([len(c) for c in combos])), len(crop_of)))
    for r, parts in enumerate(itertools.product(*combos)):
        xs[r, np.concatenate(parts)] = 1
    return xs


def portfolio_events(W, X, crop_of, mode="total", thr=THR, share=SHARE):
    """Failure indicator per (basket, year): 1 fail, 0 ok, NaN if no member has data that year.

    W: (P x N) weights, 0 = supplier not in the basket. X: (N x T) deviations.
    Members with NaN are dropped and the remaining weights renormalised.
    """
    X = np.asarray(X, float)
    ok = ~np.isnan(X)
    X0 = np.where(ok, X, 0.0)
    den = W @ ok

    def dev_of(Wm):
        d = Wm @ ok
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d > 0, (Wm @ X0) / d, np.nan)

    with np.errstate(invalid="ignore"):
        if mode == "total":
            out = dev_of(W) < thr
        elif mode == "share":
            F0 = np.where(ok, X < thr, 0.0)
            with np.errstate(divide="ignore"):
                out = np.where(den > 0, (W @ F0) / den, np.nan) >= share
        elif mode == "any_crop":
            crop_of = np.asarray(crop_of)
            per = [dev_of(W * (crop_of == c)) for c in np.unique(crop_of)]
            per = [p for p in per if not np.all(np.isnan(p))]
            out = np.nanmin(np.stack(per), axis=0) < thr
        else:
            raise ValueError(mode)
    return np.where(den > 0, out.astype(float), np.nan)


def l50(xs, X, crop_of, mode="total"):
    """L50 of each basket (rows of xs): number of historical years it fails."""
    return np.nansum(portfolio_events(xs, X, crop_of, mode), axis=1)
