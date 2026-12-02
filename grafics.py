"""Plots of a QAOA run.
run.py calls make_all(ctx) at the end when params.PLOTS = True; every image goes to <OUTPUT_DIR>/<PLOTS_DIR>/.

ctx (built by run.py): h, J, E (energy of every basis state), prob (final QAOA frequencies), ok (allowed-state mask
or None), gs (indices of the exact ground states or None), best (index of the best QAOA state), groups, quotas,
v (optimal parameters), p, scan, trace, shots, method, labels (supplier names "region-crop", or None)."""
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import transpile

import params as cfg
from qaoa_circuit import prob_fn, qaoa_circuit

ACCENT, GREY, LIGHT = "#d1495b", "#8d99ae", "#f4c7cc"      # ground state / everything else / highlighted cell


def _save(fig, name, **kw):
    folder = os.path.join(cfg.OUTPUT_DIR, cfg.PLOTS_DIR)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=cfg.PLOT_DPI, bbox_inches="tight", **kw)
    plt.close(fig)
    return path


def _ket(s, n):                                # qubit 0 written first, as in run.py
    return "|" + "".join(str((s >> i) & 1) for i in range(n)) + ">"


def _allowed(c):
    return np.ones(len(c["E"]), bool) if c["ok"] is None else c["ok"]


# 1 ---------------------------------------------------------------------------------------------
def spectrum(c):
    """Energy vs final probability of every allowed portfolio."""
    E, prob = c["E"], c["prob"]
    ok = _allowed(c)
    idx = np.flatnonzero(ok)
    if len(idx) > 200_000:                     # keep the figure light for large n
        idx = np.union1d(np.random.default_rng(0).choice(idx, 200_000, replace=False), np.argsort(prob)[::-1][:50])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(E[idx], np.maximum(prob[idx], 1e-9), s=10, color=GREY, alpha=0.6, label="portfolios")
    if c["gs"] is not None:
        ax.scatter(E[c["gs"]], prob[c["gs"]], s=110, color=ACCENT, marker="*", zorder=3, label="ground state (exact)")
    ax.scatter(E[c["best"]], prob[c["best"]], s=70, facecolors="none", edgecolors="black", zorder=4, label="QAOA best state")
    ax.axhline(1 / ok.sum(), color="black", ls=":", lw=1, label="uniform probability")
    ax.axvline(float(prob @ E), color="tab:blue", ls="--", lw=1, label="<H> of the QAOA state")
    ax.axvline(float(E[ok].mean()), color="tab:orange", ls="--", lw=1, label="<H> of a uniform state")
    ax.set_yscale("log")
    ax.set_xlabel("energy E(x)")
    ax.set_ylabel("probability in the final QAOA state")
    ax.set_title("QAOA moves probability towards low-energy portfolios")
    ax.legend(fontsize=8)
    return _save(fig, "01_spectrum.png")


# 2 ---------------------------------------------------------------------------------------------
def top_states(c, k=10):
    """The k most probable states of the final QAOA state, each one labelled only with its energy."""
    E, prob = c["E"], c["prob"]
    k = min(k, len(prob))
    top = np.argsort(prob)[::-1][:k]
    gs = set(c["gs"].tolist()) if c["gs"] is not None else set()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(range(k), prob[top], color=[ACCENT if s in gs else GREY for s in top])
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"E = {E[s]:.2f}" for s in top], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("probability")
    ax.set_ylabel("energy of the state")
    ax.set_title(f"Top {k} most probable states" + ("  (red = ground state)" if gs else ""))
    return _save(fig, "02_top_states.png")


# 3 ---------------------------------------------------------------------------------------------
def convergence(c):
    """<H_c> at every simulator evaluation of the best restart; the black line is the best value so far."""
    if not c["trace"]:
        return None
    r, q, f = (np.array(x) for x in zip(*c["trace"]))
    keep = r == r[f.argmin()]                      # restart that reached the lowest <H_c>
    q, f = q[keep], f[keep]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(f, ".", color=GREY, ms=4, label=r"$\langle H_c\rangle$ per iteration")
    ax.plot(np.minimum.accumulate(f), color="black", lw=1.5, label="best so far")
    for k in np.flatnonzero(np.diff(q)):           # a new layer is added here (INTERP)
        ax.axvline(k + 0.5, color=GREY, lw=0.6, ls=":")
    if c["gs"] is not None:
        ax.axhline(float(c["E"][c["gs"][0]]), color=ACCENT, ls="--", lw=1, label="ground-state energy")
    ax.set_xlabel("iteration  (dotted lines: one more layer p)")
    ax.set_ylabel(r"$\langle H_c\rangle$")
    ax.set_title("QAOA convergence")
    ax.legend(fontsize=8)
    return _save(fig, "03_convergence.png")


# 4 ---------------------------------------------------------------------------------------------
def layers(c):
    """Approximation ratio and ground-state probability as the number of layers p grows."""
    if c["gs"] is None or not c["scan"]:
        return None
    E, ok = c["E"], _allowed(c)
    w = E.max() - E.min()
    Emin, Emax = E[ok].min(), E[ok].max()
    ps = sorted(c["scan"])
    ratio, pg = [], []
    for q in ps:
        qc = qaoa_circuit(c["h"] / w, c["J"] / w, q, c["groups"], c["quotas"])
        pr = prob_fn(qc, c["shots"], 0, c["method"])(c["scan"][q][1])
        ratio.append((Emax - pr @ E) / (Emax - Emin))
        pg.append(pr[c["gs"]].sum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(ps, ratio, "o-", label="QAOA")
    a1.axhline((Emax - E[ok].mean()) / (Emax - Emin), color="tab:orange", ls="--", label="uniform state")
    a1.set_ylim(0, 1.02)
    a1.set_ylabel(r"approximation ratio of $\langle H\rangle$  (1 = ground energy)")
    a1.set_title("Quality of the average energy")
    a2.plot(ps, pg, "o-", color=ACCENT, label="QAOA")
    a2.axhline(len(c["gs"]) / ok.sum(), color="black", ls=":", label="uniform state")
    a2.set_ylabel("probability of the ground state")
    a2.set_title("Probability of the exact answer")
    for a in (a1, a2):
        a.set_xlabel("layers p")
        a.set_xticks(ps)
        a.legend(fontsize=8)
    fig.text(0.5, -0.04, "The optimizer minimizes <H>, not the ground-state probability, so the right panel need not grow with p.",
             ha="center", fontsize=8)
    return _save(fig, "04_layers.png")


# 5 ---------------------------------------------------------------------------------------------
def _scaling_rows(c):
    """(n, depth, cx, seconds per evaluation) for a dense Ising with X mixer; computed once, shared by both plots."""
    if "_scaling" not in c:
        rng = np.random.default_rng(0)
        p, rows = cfg.LAYERS, []
        for n in cfg.SCALING_QUBITS:
            qc = qaoa_circuit(rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1), p)
            v = rng.uniform(0, 1, 2 * p)
            t = transpile(qc.assign_parameters(v), basis_gates=cfg.BASIS_GATES, optimization_level=0)
            pf = prob_fn(qc, c["shots"], 0, c["method"])   # setup is not timed
            t0 = time.time()
            pf(v)
            rows.append((n, t.depth(), t.count_ops().get("cx", 0), time.time() - t0))
        c["_scaling"] = tuple(np.array(x, float) for x in zip(*rows))
    return c["_scaling"]


def scaling_circuit(c):
    """CNOT count and depth of the circuit vs number of qubits."""
    n, depth, cx, _ = _scaling_rows(c)
    p = cfg.LAYERS
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(n, cx, "o-", label="CNOT (measured)")
    ax.semilogy(n, p * n * (n - 1), "k--", lw=1, label=r"$p\,n(n-1)$  (2 CNOT per ZZ term)")
    ax.semilogy(n, depth, "s-", label="depth")
    ax.set_xlabel("qubits n")
    ax.set_title(f"Circuit size  (dense Ising, X mixer, p = {p})")
    ax.legend(fontsize=8)
    return _save(fig, "05_scaling_circuit.png")


def scaling_time(c):
    """Simulation time of one evaluation vs number of qubits."""
    n, _, _, dt = _scaling_rows(c)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(n, dt, "o-", label=f"Aer sampler ({c['method']}), {c['shots']} shots, 1 evaluation")
    ax.set_xlabel("qubits n")
    ax.set_ylabel("seconds")
    ax.set_title("Simulation time per evaluation")
    ax.legend(fontsize=8)
    return _save(fig, "06_scaling_time.png")


# 6 ---------------------------------------------------------------------------------------------
def observed(c, k=10):
    """Bitstrings observed in the final experiment, lowest energy first, with the energy of each."""
    E, prob, n = c["E"], c["prob"], len(c["h"])
    seen = np.flatnonzero(prob)
    top = seen[np.argsort(E[seen], kind="stable")][:k]
    rows = [[_ket(s, n), f"{E[s]:.3f}"] for s in top]
    fig, ax = plt.subplots(figsize=(6, 0.38 * len(rows) + 0.9))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["bitstring (qubit 0 first)", "energy"],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.4)
    for i in range(len(rows)):
        t[i + 1, 0].get_text().set_family("monospace")
    for j in range(2):                             # lowest energy = the solution
        t[1, j].set_facecolor(LIGHT)
        t[1, j].get_text().set_fontweight("bold")
    ax.set_title(f"{len(seen)} different bitstrings observed; the {len(rows)} with the lowest energy\n"
                 "(highlighted: lowest energy = the solution)", fontsize=10)
    return _save(fig, "07_observed_bitstrings.png")
# 7 ---------------------------------------------------------------------------------------------
def solution(c):
    """The solution in plain words: how many suppliers of each crop are selected in each region (table)."""
    labels, n = c.get("labels"), len(c["h"])
    parts = [str(x).split("-", 1) for x in labels] if labels else []
    if len(parts) != n or any(len(x) != 2 for x in parts):
        print("  [plots] solution table skipped: it needs supplier labels written as 'region-crop'")
        return None
    regions = sorted({r for r, _ in parts})
    crops = list(dict.fromkeys(k for _, k in parts))
    exists = set(map(tuple, parts))
    chosen = {tuple(parts[i]) for i in range(n) if (c["best"] >> i) & 1}
    cell = lambda r, k: ("1" if (r, k) in chosen else "0") if (r, k) in exists else "-"
    rows = [[f"Region {r}"] + [cell(r, k) for k in crops] for r in regions]
    rows.append(["Total"] + [str(sum(1 for r in regions if (r, k) in chosen)) for k in crops])
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(crops), 0.4 * len(rows) + 0.9))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["region"] + crops, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.5)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if j and v not in ("0", "-") and i < len(rows) - 1:
                t[i + 1, j].set_facecolor(LIGHT)
                t[i + 1, j].get_text().set_fontweight("bold")
    for j in range(len(crops) + 1):
        t[len(rows), j].get_text().set_fontweight("bold")
    ax.set_title(f"Solution found by QAOA: suppliers selected per region and crop\n(energy = {c['E'][c['best']]:.3f})", fontsize=11)
    return _save(fig, "08_solution.png")


STEPS = [("spectrum", spectrum), ("top_states", top_states), ("convergence", convergence), ("layers", layers),
         ("scaling_circuit", scaling_circuit), ("scaling_time", scaling_time), ("observed", observed),
         ("solution", solution)]


def make_all(ctx):
    """Draws every plot; a failing plot is reported and does not stop the run. Returns the list of image paths."""
    paths = []
    for name, fn in STEPS:
        if name.startswith("scaling") and not cfg.PLOT_SCALING:
            continue
        try:
            path = fn(ctx)
            if path:
                paths.append(path)
        except Exception as ex:                # noqa: BLE001  (keep the run alive, say what failed)
            print(f"  [plots] {name} failed: {type(ex).__name__}: {ex}")
    return paths
