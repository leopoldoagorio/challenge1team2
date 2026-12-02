"""Team QUBO (qubo/qubo_cov_<instance>.json from generateQ.py)  ->  Ising file for run.py  (h, J, labels).

    python make_hamiltonian.py qubo_cov_small.json xy         # risk only x' Sigma x; quotas via the XY mixer
    python make_hamiltonian.py qubo_cov_small.json penalty    # the JSON's own Q (risk + B*quota penalty); X mixer

QUBO -> Ising with x = (1 - Z)/2   (bit 1 = selected = Z -1), Q symmetric, E(x) = x'Qx + offset:
    J_ij = Q_ij / 2  (i<j)          h_i = -Q_ii / 2 - sum_{j != i} Q_ij / 2          const = offset + sum_i Q_ii/2 + sum_{i<j} Q_ij/2
"""
import json
import sys

import numpy as np

path, mode = sys.argv[1], sys.argv[2]
d = json.load(open(path))
Q, offset = (np.array(d["Sigma"]), 0.0) if mode == "xy" else (np.array(d["Q"]), d["offset"])
n = len(Q)

J = np.triu(Q, 1) / 2
h = -np.diag(Q) / 2 - (Q.sum(1) - np.diag(Q)) / 2
const = offset + np.diag(Q).sum() / 2 + np.triu(Q, 1).sum() / 2

crops = list(d["quotas"])                                    # crop names in quota order
groups = [np.flatnonzero(np.array(d["crop"]) == c).tolist() for c in crops]
quotas = [d["quotas"][c] for c in crops]
out = path.replace("qubo_cov_", "hamiltonian_").replace(".json", f"_{mode}.npz")
np.savez(out, h=h, J=J, labels=np.array(d["ids"]), const=const, crop_names=np.array(crops), quotas=np.array(quotas))

# check: Ising energy + const = x'Qx + offset  (all 2^n states if n <= 14, otherwise 200000 random ones)
rng = np.random.default_rng(0)
s = np.arange(2 ** n) if n <= 14 else rng.integers(0, 2 ** n, 200000)
x = (s[:, None] >> np.arange(n)) & 1
z = 1 - 2 * x
err = np.abs(z @ h + ((z @ J) * z).sum(1) + const - (((x @ Q) * x).sum(1) + offset)).max()
print(f"{out}: n={n}  max |E_ising + const - E_qubo| = {err:.1e}")
print(f"   params.py:  HAMILTONIAN = \"{out}\"   MIXER = \"{'XY' if mode == 'xy' else 'X'}\"")
if mode == "xy":
    print(f"   GROUPS = {groups}\n   QUOTAS = {quotas}")
