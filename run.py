"""
Runs everything:  Hamiltonian -> QAOA circuit -> optimization -> ground state -> resources -> files.

USAGE: 
python run.py (parameters live in params.py)
"""
# libraries

import json
import os
import runpy

import numpy as np
from qiskit import qasm3, transpile

import params as cfg
from qaoa_circuit import energies, qaoa

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    """Returns h, J and the supplier labels (None if the file has no 'labels' array)."""
    if cfg.HAMILTONIAN == "test":
        rng = np.random.default_rng(cfg.TEST_SEED)
        n = cfg.N_TEST
        return rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1), None
    d = np.load(cfg.HAMILTONIAN)
    labels = d["labels"].astype(str).tolist() if "labels" in d.files else None
    return d["h"].astype(float), d["J"].astype(float), labels


def validate(h, J, labels):
    n = len(h)
    if J.shape != (n, n):
        raise ValueError(f"J must be {n}x{n} (like h), but it is {J.shape}")
    if not np.allclose(J, np.triu(J, 1)):
        raise ValueError("J must be upper triangular with zero diagonal (each pair once)")
    if labels is not None and len(labels) != n:
        raise ValueError(f"'labels' has {len(labels)} entries but h has {n}")
    if cfg.MIXER not in ("X", "XY"):
        raise ValueError("MIXER must be 'X' or 'XY'")
    if cfg.MIXER == "XY":
        if sorted(q for g in cfg.GROUPS for q in g) != list(range(n)):
            raise ValueError(f"GROUPS must partition the qubits 0..{n - 1} without repeating or omitting any")
        if len(cfg.GROUPS) != len(cfg.QUOTAS) or any(not 0 <= k <= len(g) for g, k in zip(cfg.GROUPS, cfg.QUOTAS)):
            raise ValueError("QUOTAS needs one value per group, between 0 and the group size")


def describe(bits, labels):
    """A basis state in every form we need.
    ket        : qubit 0 written first      (our convention: bits[i] = qubit i = supplier i)
    ket_qiskit : qubit 0 written last       (the convention of Qiskit's counts / bitstrings)"""
    s = "".join(str(int(b)) for b in bits)
    sel = np.flatnonzero(bits).tolist()
    return {"bits": [int(b) for b in bits], "ket": f"|{s}>", "ket_qiskit": f"|{s[::-1]}>", "selected": sel,
            "suppliers": [labels[i] for i in sel] if labels else None}


def show(title, st, E):
    print(f"{title:<24}{st['ket']}   E = {E:.4f}   selected qubits = {st['selected']}")
    if st["suppliers"]:
        print(f"{'':<24}suppliers: {', '.join(st['suppliers'])}")


def main():
    h, J, labels = load()
    validate(h, J, labels)
    n, p = len(h), cfg.LAYERS
    xy = cfg.MIXER == "XY"
    groups = [np.array(g) for g in cfg.GROUPS] if xy else None
    quotas = list(cfg.QUOTAS) if xy else None
    print(f"Hamiltonian: n={n} qubits, {np.count_nonzero(J)} couplings | mixer {cfg.MIXER} | p={p} | Aer ({cfg.AER_METHOD}), {cfg.SHOTS} shots")
    if n > 20:
        print("WARNING: with n > 20 each simulator evaluation takes seconds or more; optimization will be slow.")

    if cfg.VERIFY:
        print("\n== Circuit verification (test_circuit.py) ==")
        runpy.run_path(os.path.join(HERE, "test_circuit.py"))

    print("\n== QAOA ==")
    scan, trace = ({}, []) if cfg.PLOTS else (None, None)     # extra records, only needed by grafics.py
    bits, e, qc, v, prob = qaoa(h, J, p, groups, quotas, cfg.RESTARTS, cfg.MAXITER, cfg.SEED, scan, trace,
                                  cfg.SHOTS, cfg.AER_METHOD)
    print(f"  (probabilities are frequencies of {cfg.SHOTS} samples; best state = lowest-energy sampled bitstring)")
    E = energies(h, J)
    best = describe(bits, labels)

    out = {"n": n,
           "mixer": cfg.MIXER,
           "layers": p,
           "shots": cfg.SHOTS,
           "aer_method": cfg.AER_METHOD,
           "bits": best["bits"],
           "selected": best["selected"],
           "best_found": {**best, "E": float(e)},
           "E_qaoa": float(e),
           "E_expected": float(prob @ E),
           "gamma": v[:p].tolist(),
           "beta": v[p:].tolist()
           }

    top = np.argsort(prob)[::-1][:5]
    out["top5"] = [{**describe((s >> np.arange(n)) & 1, labels), "prob": float(prob[s]), "E": float(E[s])} for s in top]

    ok, gs = None, None
    if n <= cfg.BRUTE_FORCE_MAX_QUBITS:
        X = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
        ok = np.all([X[:, g].sum(1) == k for g, k in zip(cfg.GROUPS, cfg.QUOTAS)], axis=0) if xy else np.ones(2 ** n, bool)
        Emin, Emax, Emean = E[ok].min(), E[ok].max(), E[ok].mean()
        tol = 1e-9 * (Emax - Emin)
        gs = np.flatnonzero(ok & (E <= Emin + tol))           # all ground states (degenerate ones included)
        ground = describe((gs[0] >> np.arange(n)) & 1, labels)
        out["ground_state"] = {**ground,
                               "E": float(Emin),
                               "degeneracy": int(len(gs)),
                               "all_ground_states": [((s >> np.arange(n)) & 1).tolist() for s in gs[:10]]
                               }
        out.update(E_exact=float(Emin),
                   is_optimal=bool(e <= Emin + tol),
                   P_ground=float(prob[gs].sum()),
                   P_uniform=float(len(gs) / ok.sum()),
                   approx_ratio=float((Emax - prob @ E) / (Emax - Emin)),
                   approx_ratio_random=float((Emax - Emean) / (Emax - Emin))
                   )

        print("Ground state of H (exact, brute force over the allowed portfolios):")
        show("  ground state", ground, Emin)
        print(f"  degeneracy = {len(gs)}" + ("   (all ground states are in out['ground_state']['all_ground_states'])" if len(gs) > 1 else ""))
        show("  QAOA best state", best, e)
        print(f"  QAOA state = ground state?  {out['is_optimal']}")
        print(f"  Probability of the ground state in the final QAOA state: {out['P_ground']:.4f}  (uniform: {out['P_uniform']:.4f})")
        print(f"  <H> = {out['E_expected']:.4f}   approximation ratio: QAOA = {out['approx_ratio']:.3f}  vs  random = {out['approx_ratio_random']:.3f}")
    else:
        out["ground_state"] = None
        print(f"n > {cfg.BRUTE_FORCE_MAX_QUBITS}: the exact ground state is not computed (too many states).")
        show("  QAOA best state", best, e)
        print("  (this is an approximation of the ground state, not a certified one)")

    qb = qc.assign_parameters(v)
    t = transpile(qb, basis_gates=cfg.BASIS_GATES, optimization_level=0)
    ops = t.count_ops()
    out.update(depth=t.depth(),
               cx=int(ops.get("cx", 0)),
               gates=int(sum(ops.values()))
               )
    print(f"Circuit (basis {cfg.BASIS_GATES}): depth = {out['depth']}, CNOT = {out['cx']}, gates = {out['gates']}")

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(cfg.OUTPUT_DIR, "result.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(cfg.OUTPUT_DIR, "circuit.qasm"), "w") as f:
        f.write(qasm3.dumps(t))
    saved = "result.json, circuit.qasm"
    if cfg.SAVE_STATE:
        np.savez(os.path.join(cfg.OUTPUT_DIR, "state.npz"), probabilities=prob, energies=E)
        saved += ", state.npz"
    print(f"\nSaved in {cfg.OUTPUT_DIR}/: {saved}")

    if cfg.PLOTS:
        import grafics
        print("\n== Plots (grafics.py) ==")
        paths = grafics.make_all(dict(h=h, J=J, E=E, prob=prob, ok=ok, gs=gs, best=int((bits << np.arange(n)).sum()), labels=labels,
                                      groups=groups, quotas=quotas, v=v, p=p, scan=scan, trace=trace,
                                      shots=cfg.SHOTS, method=cfg.AER_METHOD))
        print(f"{len(paths)} images in {os.path.join(cfg.OUTPUT_DIR, cfg.PLOTS_DIR)}/: {', '.join(os.path.basename(x) for x in paths)}")


if __name__ == "__main__":
    main()
