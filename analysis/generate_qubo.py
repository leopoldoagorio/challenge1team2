"""Build the covariance QUBO of each instance and write it to qubo/qubo_cov_<instance>.json.

    E(x) = x' Sigma x + B * sum_c (sum_{i in crop c} x_i - T_c)^2  =  x' Q x + offset,   x in {0,1}^n

w_ij = Sigma_ij = sample covariance of the yield deviations of suppliers i and j (pairwise-complete years).
Using x_i^2 = x_i, each crop's penalty adds B(1 - 2 T_c) to Q_ii, B to Q_ij for every pair i != j in the
crop, and B T_c^2 to the offset. Q is symmetric, so each off-diagonal pair counts twice.

B_safe = max_i (|Sigma_ii| + 2 sum_{j != i} |Sigma_ij|) is the most one bit flip can change x' Sigma x;
B > B_safe guarantees the QUBO minimum meets the quotas (smaller B often still works, see the check).
"large" is the full database (86 suppliers).

Run from the repository root:  python analysis/generate_qubo.py
Next step:                      python make_hamiltonian.py qubo/qubo_cov_small.json xy
"""

import json

import numpy as np

import common as L

B = 2.0                                     # penalty weight
INSTANCES = ["small", "medium", "large"]
TEST_FROM = None                            # e.g. 2013: fit Sigma only on earlier years; None = all years
OUT = L.ROOT / "qubo"
SOURCE = {"small": "small", "medium": "medium", "large": "full"}


def safe_B(Sig):
    d = np.abs(np.diag(Sig))
    return float(np.max(d + 2 * (np.abs(Sig).sum(1) - d)))


def covariance_qubo(crop_of, quotas, Sig, B):
    Q, offset = Sig.copy(), 0.0
    for c, T in quotas.items():
        idx = np.flatnonzero(crop_of == c)
        Q[np.ix_(idx, idx)] += B          # B on every pair in the crop, and on the diagonal ...
        Q[idx, idx] += -2 * B * T         # ... so the diagonal gets B(1 - 2T)
        offset += B * T ** 2
    return Q, offset


def energy(xs, Q, offset):
    return np.einsum("pi,ij,pj->p", xs, Q, xs) + offset


for inst in INSTANCES:
    _, quotas, sup, dev = L.load_instance(SOURCE[inst])
    X, years, crop_of = dev.to_numpy(), dev.columns.to_numpy(), sup.crop.to_numpy()
    fit = np.ones(len(years), bool) if TEST_FROM is None else years < TEST_FROM
    Sig = L.covariance(X[:, fit])
    B_s = safe_B(Sig)
    Q, offset = covariance_qubo(crop_of, quotas, Sig, B)

    # checks: E(x) = x'Sigma x on every feasible basket; brute force over all bitstrings when n <= 20
    msg = ""
    if inst != "large":   # large has ~1e15 feasible baskets
        xf = L.enumerate_feasible(crop_of, quotas)
        obj = np.einsum("pi,ij,pj->p", xf, Sig, xf)
        assert np.allclose(energy(xf, Q, offset), obj), "E(x) != x'Sigma x on a feasible x"
        msg = f"feasible argmin x'Sx = {obj.min():.4f} over {len(xf)} baskets"
        n = len(sup)
        if n <= 20:
            allx = ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1).astype(float)
            e = energy(allx, Q, offset)
            same = np.array_equal(allx[e.argmin()], xf[obj.argmin()])
            msg += f"; all 2^{n} bitstrings: QUBO min {e.min():.4f}, {'same basket' if same else 'DIFFERENT basket'}"

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"qubo_cov_{inst}.json"
    json.dump({
        "instance": inst, "source": L.FILES[SOURCE[inst]],
        "objective": "x' Sigma x, Sigma = sample covariance of relative_deviation (pairwise-complete years)",
        "energy": "E(x) = x' Q x + offset, x in {0,1}^n, Q symmetric (off-diagonal pairs count twice)",
        "fit_years": [int(y) for y in years[fit]],
        "B": B, "B_safe": B_s, "offset": offset, "quotas": quotas,
        "ids": list(sup.index), "crop": list(crop_of), "microregion": list(sup.microregion),
        "Q": Q.tolist(), "Sigma": Sig.tolist(),
    }, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"{inst:6s}: n={len(sup):2d}  quotas {quotas}  B={B:g} (B_safe {B_s:.3f})  offset={offset:.3f}  -> {path.name}"
          + (f"\n        {msg}" if msg else ""))
