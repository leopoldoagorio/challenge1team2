"""Checks qaoa_circuit.py: (1) circuit = independent NumPy simulation, (2) QAOA vs brute force, (3) XY keeps the quota,
(4) circuit resources, (5) Aer Sampler frequencies = exact probabilities."""
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qaoa_circuit import qaoa_circuit, qaoa, energies, bonds_ring, prob_fn

rng = np.random.default_rng(1)


def aer_state(qc):
    """Exact amplitudes from Aer (save_statevector); only used here, to compare with the NumPy simulation."""
    sim = AerSimulator(method="statevector")
    c = qc.copy()
    c.save_statevector()
    return np.asarray(sim.run(transpile(c, sim)).result().get_statevector())


def apply(psi, U, qubits, n):
    """Applies U (2^k x 2^k) to the given qubits; qubit i lives on axis n-1-i of the tensor."""
    k = len(qubits)
    axes = [n - 1 - q for q in qubits][::-1]                 # qubit 0 of the list is the least significant bit of U
    psi = np.moveaxis(psi, axes, range(k))
    psi = (U @ psi.reshape(2 ** k, -1)).reshape(psi.shape)
    return np.moveaxis(psi, range(k), axes)


def sim_numpy(h, J, gam, bet, groups=None, quotas=None):
    n, p = len(h), len(gam)
    E = energies(h, J)
    if groups is None:
        psi = np.full(2 ** n, 2 ** (-n / 2), complex)
    else:
        X = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
        ok = np.array([all(x[g].sum() == k for g, k in zip(groups, quotas)) for x in X])
        psi = ok / np.sqrt(ok.sum()) + 0j
    psi = psi.reshape((2,) * n)
    for k in range(p):
        psi = (np.exp(-1j * gam[k] * E) * psi.reshape(-1)).reshape((2,) * n)
        c, s = np.cos(bet[k]), np.sin(bet[k])
        if groups is None:
            for i in range(n):
                psi = apply(psi, np.array([[c, -1j * s], [-1j * s, c]]), [i], n)
        else:
            U = np.array([[1, 0, 0, 0], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [0, 0, 0, 1]])
            for a, b in bonds_ring(groups):
                psi = apply(psi, U, [a, b], n)
    return psi.reshape(-1)


def ising(n):
    return rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1)


# 1) circuit vs NumPy ----------------------------------------------------------------
print("1) Circuit vs independent NumPy simulation (|<a|b>| = 1 means the same state)")
for name, groups, quotas in [("X ", None, None), ("XY", [np.arange(0, 3), np.arange(3, 6)], [1, 2])]:
    h, J = ising(6); p = 2
    gam, bet = rng.uniform(0, 2, p), rng.uniform(0, 1.5, p)
    qc = qaoa_circuit(h, J, p, groups, quotas)
    a = aer_state(qc.assign_parameters(np.r_[gam, bet]))
    b = sim_numpy(h, J, gam, bet, groups, quotas)
    print(f"   {name} mixer: |<circuit|numpy>| = {abs(np.vdot(a, b)):.12f}")

# 2) standard QAOA vs brute force ----------------------------------------------------
print("2) QAOA (X mixer), n=8, p=3, vs brute force")
h, J = ising(8)
E = energies(h, J)
bits, e, qc, v, prob = qaoa(h, J, p=3)
s = int((bits << np.arange(8)).sum())
print(f"   E_QAOA = {e:.4f}   exact E_min = {E.min():.4f}   same bitstring? {s == E.argmin()}")
print(f"   <C> = {prob @ E:.4f}   P(optimum) = {prob[E.argmin()]:.3f}   (uniform = {1/256:.4f})")

# 3) XY: quota conserved -------------------------------------------------------------
print("3) QAOA-XY, n=8, groups of 4 and 4, quotas [1, 2]")
groups, quotas = [np.arange(0, 4), np.arange(4, 8)], [1, 2]
h, J = ising(8)
E = energies(h, J)
X = (np.arange(256)[:, None] >> np.arange(8)) & 1
feasible = np.array([all(x[g].sum() == k for g, k in zip(groups, quotas)) for x in X])
bits, e, qc, v, prob = qaoa(h, J, p=3, groups=groups, quotas=quotas)
s = int((bits << np.arange(8)).sum())
print(f"   feasible states = {feasible.sum()} (expected {4 * 6})   probability outside the feasible set = {prob[~feasible].sum():.2e}")
print(f"   E_QAOA = {e:.4f}   feasible E_min = {E[feasible].min():.4f}   same? {s == np.flatnonzero(feasible)[E[feasible].argmin()]}")

# resources
print("4) Circuit resources (p=1, n=8, dense Ising)")
for name, g, x in [("X ", None, None), ("XY", groups, quotas)]:
    q = transpile(qaoa_circuit(h, J, 1, g, x), basis_gates=["rz", "rx", "ry", "cx", "x", "h", "sx"], optimization_level=0)
    print(f"   {name}: depth={q.depth()}  cx={q.count_ops().get('cx', 0)}  total gates={sum(q.count_ops().values())}")

# 5) Aer Sampler vs exact probabilities ----------------------------------------------
print("5) Aer Sampler frequencies vs exact probabilities (n=6, p=2, 20000 shots; expected total variation ~0.02)")
for name, g, x in [("X ", None, None), ("XY", [np.arange(0, 3), np.arange(3, 6)], [1, 2])]:
    h6, J6 = ising(6)
    qc6 = qaoa_circuit(h6, J6, 2, g, x)
    v6 = rng.uniform(0, 1.5, 4)
    exact = np.abs(aer_state(qc6.assign_parameters(v6))) ** 2
    freq = prob_fn(qc6, shots=20000)(v6)
    print(f"   {name}: total variation(sampler, exact) = {0.5 * np.abs(freq - exact).sum():.3f}")
