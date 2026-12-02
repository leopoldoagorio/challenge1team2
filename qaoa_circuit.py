"""QAOA in Qiskit for an Ising Hamiltonian  H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j.

Convention: qubit i <-> supplier i; bit 1 = selected (Z = -1), bit 0 = not selected (Z = +1).
J is upper triangular (each pair appears once).
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import XXPlusYYGate, StatePreparation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from scipy.optimize import minimize


def bonds_ring(groups):
    """Ring bonds of every group, used by the XY mixer (even bonds first, then odd bonds).

    Parameters:
        groups: list of arrays. Qubit indices of each crop.

    Returns:
        list of (a, b) tuples with a < b. Groups of 1 qubit give no bond; groups of 2 give one.
    """
    out = []
    for g in groups:
        m = len(g)
        ring = [(int(g[t]), int(g[(t + 1) % m])) for t in [*range(0, m, 2), *range(1, m, 2)]] if m > 1 else []
        out += list(dict.fromkeys(tuple(sorted(e)) for e in ring))
    return out


def dicke(m, k):
    """Dicke state: uniform superposition of the m-bit strings with exactly k ones.

    Parameters:
        m: int. Number of bits (qubits of the group).
        k: int. Number of ones (quota of the group).

    Returns:
        array of length 2^m. Normalized amplitudes of the state.
    """
    ones = np.array([bin(s).count("1") == k for s in range(2 ** m)], float)
    return ones / np.linalg.norm(ones)


def qaoa_circuit(h, J, p, groups=None, quotas=None):
    """QAOA circuit with p layers (cost layer + mixer layer).

    Parameters:
        h: array (n,). Local fields of H = sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j.
        J: array (n, n). Upper triangular couplings, zero diagonal.
        p: int. Number of layers.
        groups: list of arrays or None. None -> X mixer (initial state |+>^n);
            otherwise XY mixer, one group per crop (initial state: Dicke state per group).
        quotas: list of int. Suppliers to select in each group (only used with groups).

    Returns:
        QuantumCircuit of n qubits, no measurements, with 2p free parameters t:
        t[0..p-1] = gamma (cost), t[p..2p-1] = beta (mixer).
    """
    n = len(h)
    t = ParameterVector("t", 2 * p)
    qc = QuantumCircuit(n)
    if groups is None:
        qc.h(range(n))
    else:
        for g, k in zip(groups, quotas):
            qc.append(StatePreparation(dicke(len(g), k)), [int(q) for q in g])
    for k in range(p):
        gam, bet = t[k], t[p + k]
        for i in range(n):                                   # exp(-i gam h_i Z_i)
            if h[i]:
                qc.rz(2 * gam * h[i], i)
        for i, j in zip(*np.nonzero(J)):                     # exp(-i gam J_ij Z_i Z_j)
            qc.rzz(2 * gam * J[i, j], int(i), int(j))
        if groups is None:
            for i in range(n):                               # exp(-i bet X_i)
                qc.rx(2 * bet, i)
        else:
            for a, b in bonds_ring(groups):                  # exp(-i bet (XX+YY)/2)
                qc.append(XXPlusYYGate(2 * bet), [a, b])
    return qc


def energies(h, J):
    """Energy of every bitstring (diagonal of H), computed in chunks to save memory.

    Parameters:
        h: array (n,). Local fields.
        J: array (n, n). Upper triangular couplings.

    Returns:
        array of length 2^n. Entry s is the energy of the bitstring with qubit i = bit i of s
        (the same convention as Qiskit).
    """
    n = len(h)
    E = np.empty(2 ** n)
    step = 1 << 18                                           # in chunks: one 2^n x n matrix would need ~40 GB at n = 26
    for a in range(0, 2 ** n, step):
        Z = 1.0 - 2 * ((np.arange(a, min(a + step, 2 ** n))[:, None] >> np.arange(n)) & 1)
        E[a:a + len(Z)] = Z @ h + ((Z @ J) * Z).sum(1)
    return E


def prob_fn(qc, shots=4096, seed=0, method="statevector"):
    """Builds a function that samples the circuit with Aer and returns the measured frequencies.

    Parameters:
        qc: QuantumCircuit. Parametrized Qiskit circuit (it is not modified).
        shots: int. Number of measurements per evaluation.
        seed: int. Seed of the sampler, for reproducible results.
        method: str. Aer method: "statevector" (default), "automatic" or "matrix_product_state".

    Returns:
        f(v): function. v = array of circuit parameters; returns an array of length 2^n with the
        frequency of every basis state (same indexing as energies).
    """
    backend = AerSimulator(method=method, matrix_product_state_truncation_threshold = 1e-8)
    sampler = AerSamplerV2.from_backend(backend, default_shots=shots, seed=seed)
    c = qc.copy()
    c.measure_all()
    isa = generate_preset_pass_manager(backend=backend, optimization_level=1).run(c)    # once; only the angles change
    n = qc.num_qubits

    def f(v):
        counts = sampler.run([(isa, np.asarray(v, float))]).result()[0].data.meas.get_counts()
        pr = np.zeros(2 ** n)
        for k, m in counts.items():                          # key = bitstring with qubit 0 on the right
            pr[int(k, 2)] = m / shots
        return pr
    return f


def qaoa(h, J, p=3, groups=None, quotas=None, restarts=3, maxiter=200, seed=0, scan=None, trace=None,
         shots=4096, method="statevector"):
    """Optimizes the QAOA angles (gamma, beta) by minimizing <H> with COBYLA, growing the depth from 1 to p (INTERP).

    <H> is estimated from `shots` samples at every evaluation, and the answer is the lowest-energy bitstring
    that was sampled (what you would do on hardware).

    Parameters:
        h, J, groups, quotas: as in qaoa_circuit.
        p: int. Final number of layers.
        restarts: int. Random starting points; the best one is kept.
        maxiter: int. Maximum COBYLA iterations per stage.
        seed: int. Seed of the initial angles and of the sampler.
        scan: dict or None. Only for plots; filled with {depth: (<H>, angles)}, the best of all restarts.
        trace: list or None. Only for plots; filled with (restart, depth, <H>) at every evaluation.
        shots, method: as in prob_fn.

    Returns:
        (bits, E, qc, params, prob):
        bits: array of 0/1, lowest-energy bitstring sampled (qubit i = bits[i]).
        E: float. Energy of bits.
        qc: QuantumCircuit with the optimal structure (built with H divided by its spectral width).
        params: array (2p,). Optimal [gamma..., beta...].
        prob: array (2^n,). Frequencies of the final state.
    """
    E = energies(h, J)
    w = E.max() - E.min()
    hn, Jn = h / w, J / w                                    # spectral width 1: gamma has a fixed scale
    interp = lambda x, q: np.interp(np.linspace(0, 1, q), np.linspace(0, 1, len(x)), x)
    restart, cache = [0], {}

    def objective(q):
        """<H> as a function of the 2q angles, for a circuit with q layers (prepared once per depth)."""
        if q not in cache:                                   # circuit + simulator are prepared once per depth
            pf = prob_fn(qaoa_circuit(hn, Jn, q, groups, quotas), shots, seed, method)

            def f(v):
                val = float(pf(v) @ E)
                if trace is not None:
                    trace.append((restart[0], q, val))
                return val
            cache[q] = f
        return cache[q]

    def run(q, x0):
        """Minimizes <H> with q layers from the angles x0; returns the optimal angles."""
        r = minimize(objective(q), x0, method="COBYLA", options={"maxiter": maxiter})
        if scan is not None and (q not in scan or r.fun < scan[q][0]):
            scan[q] = (float(r.fun), r.x)
        return r.x

    rng, best = np.random.default_rng(seed), None
    for restart[0] in range(restarts):
        v = run(1, [rng.uniform(0, np.pi), rng.uniform(0, np.pi / 2)])
        for q in range(2, p + 1):                            # INTERP: from q-1 layers to q layers
            v = run(q, np.r_[interp(v[:q - 1], q), interp(v[q - 1:], q)])
        f = objective(p)(v)
        if best is None or f < best[0]:
            best = (f, v)
    qc = qaoa_circuit(hn, Jn, p, groups, quotas)
    prob = prob_fn(qc, shots, seed, method)(best[1])
    top = np.flatnonzero(prob)                               # readout: lowest energy among the sampled states
    s = top[E[top].argmin()]
    bits = (s >> np.arange(len(h))) & 1
    return bits, E[s], qc, best[1], prob
