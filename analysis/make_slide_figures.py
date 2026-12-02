"""Figures for the slides, written to figures/slides/.

    failure_years.png   share of the 86 suppliers losing > 50% of their harvest, per year
    risk_graph.png      covariance graph of the small instance with the basket that minimises x' Sigma x
    qubo_small.png      risk matrix + quota penalty = QUBO matrix Q (small instance)
It also prints the numbers quoted on the slides (worst year, L50 of the brute-force basket vs a random one).

Run from the repository root, after analysis/generate_qubo.py:  python analysis/make_slide_figures.py
"""

import math

import matplotlib.pyplot as plt
import numpy as np

import common as L

OUT = L.ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
GRAPH_INSTANCE = "small"
CROP_COLORS = {"beans": "#257de0", "maize": "#f47230", "cassava": "#00b894"}
INK, GREY, RED = "#2b2b2b", "#9a9a9a", "#c62f30"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

# ----------------------------------------------------------------------------- 1. systemic failure years
_, quotas_f, sup_f, dev_f = L.load_instance("full")
F = L.failure_matrix(dev_f)
share = F.mean()                                       # per year, over suppliers with data
bad = share[share > 0.5]
crop_share = {c: F[(sup_f.crop == c).to_numpy()].mean() for c in CROP_COLORS}

fig, ax = plt.subplots(figsize=(6.2, 2.6))
ax.bar(share.index, 100 * share, color=np.where(share > 0.5, RED, "#d5d8dc"), width=0.8)
ax.axhline(50, color=INK, lw=0.8, ls="--")
ax.text(2006, 52, "half of all suppliers", fontsize=8, color=INK, va="bottom", ha="center")
for y, v in bad.items():
    ax.text(y, 100 * v + 1.5, str(y), ha="center", fontsize=8, color=RED, weight="bold")
ax.set_ylabel("% of suppliers losing\n> 50% of the harvest", fontsize=9)
ax.set_ylim(0, 82); ax.set_xlim(share.index[0] - 0.8, share.index[-1] + 0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(labelsize=8)
fig.savefig(OUT / "failure_years.png", dpi=DPI, bbox_inches="tight", transparent=True)
plt.close(fig)

# ----------------------------------------------------------------------------- 2. covariance risk graph
_, quotas, sup, dev = L.load_instance(GRAPH_INSTANCE)
crop_of = sup.crop.to_numpy(); n = len(sup)
S = L.covariance(dev.to_numpy())
x = L.enumerate_feasible(crop_of, quotas)
sel = x[np.einsum("pi,ij,pj->p", x, S, x).argmin()] > 0

order = np.lexsort((sup.ibge_code.to_numpy(), crop_of))
ang = np.empty(n); ang[order] = np.pi / 2 - np.linspace(0, 2 * np.pi, n, endpoint=False)
pos = np.c_[np.cos(ang), np.sin(ang)]
fig, ax = plt.subplots(figsize=(4.6, 4.6))
iu = np.triu_indices(n, 1); mmax = np.abs(S[iu]).max()
for i, j in zip(*iu):
    w = abs(S[i, j]) / mmax; both = sel[i] and sel[j]
    ax.plot(*pos[[i, j]].T, color=RED if both else GREY, lw=0.4 + 5 * w,
            alpha=0.95 if both else 0.08 + 0.55 * w, zorder=1, solid_capstyle="round")
d = np.diag(S)
ax.scatter(*pos.T, s=80 + 420 * d / d.max(), c=[CROP_COLORS[c] for c in crop_of], zorder=2,
           edgecolors=np.where(sel, INK, "white"), linewidths=np.where(sel, 2.6, 1.0))
for k in range(n):
    cx, cy = pos[k]
    ax.annotate(sup.microregion.iloc[k], pos[k], xytext=(17 * cx, 17 * cy), textcoords="offset points",
                ha="center" if abs(cx) < 0.3 else ("left" if cx > 0 else "right"),
                va="center" if abs(cy) < 0.5 else ("bottom" if cy > 0 else "top"), fontsize=7.5,
                weight="bold" if sel[k] else "normal", color=INK if sel[k] else "#666666")
for c, col in CROP_COLORS.items():
    ax.scatter([], [], c=col, s=60, label=c)
ax.scatter([], [], facecolor="white", edgecolor=INK, lw=2.2, s=60, label="contracted")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=4, handletextpad=0.2, columnspacing=1.0)
ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(OUT / "risk_graph.png", dpi=DPI, bbox_inches="tight", transparent=True)
plt.close(fig)

# ----------------------------------------------------------------------------- numbers for the slides
worst = share.idxmax()
print(f"{len(sup_f)} suppliers in {sup_f.microregion.nunique()} microregions; worst year {worst}: "
      f"{share[worst]:.0%} of suppliers in loss50 (maize {crop_share['maize'][worst]:.0%}, "
      f"beans {crop_share['beans'][worst]:.0%}, cassava {crop_share['cassava'][worst]:.0%})")
print("years with more than half of the suppliers in loss50:", ", ".join(map(str, bad.index)))

# ----------------------------------------------------------------------------- 3. covariance basket on history
# Brute-force the basket that minimises x' Sigma x and count the historical years it fails, vs the average valid basket.
MODE = "total"
evals = {}
for inst in ["small", "medium"]:
    _, qt, sp, dv = L.load_instance(inst)
    X, co = dv.to_numpy(), sp.crop.to_numpy()
    xs = L.enumerate_feasible(co, qt)
    nfail = L.l50(xs, X, co, MODE)
    best = np.einsum("pi,ij,pj->p", xs, L.covariance(X), xs).argmin()
    evals[inst] = {"baskets": len(xs), "suppliers": len(sp), "L50_brute_force": nfail[best], "L50_random_mean": nfail.mean()}
    print(inst, {k: round(float(v), 2) for k, v in evals[inst].items()})

# ----------------------------------------------------------------------------- 4. the QUBO matrix (small)
import json  # noqa: E402

qj = json.load(open(L.ROOT / "qubo" / "qubo_cov_small.json"))
Q = np.array(qj["Q"]); lab = [f"{c[:3]}-{m[:9]}" for c, m in zip(qj["crop"], qj["microregion"])]
order_q = np.argsort([["beans", "maize", "cassava"].index(c) for c in qj["crop"]], kind="stable")
Q, lab = Q[np.ix_(order_q, order_q)], [lab[i] for i in order_q]
Sg = np.array(qj["Sigma"])[np.ix_(order_q, order_q)]
P = (Q - Sg) / qj["B"]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
for ax, (M, t) in zip(axes, [(Sg, "risk  $w$"), (P, "quota penalty"), (Q, "QUBO  $Q$")]):
    v = np.abs(M).max()
    ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for k in (4, 8):
        ax.axhline(k - 0.5, color="white", lw=1); ax.axvline(k - 0.5, color="white", lw=1)
for ax, (txt, col) in zip(axes[:1], [("beans\nmaize\ncassava", INK)]):
    for k, c in enumerate(["beans", "maize", "cassava"]):
        ax.text(-1, 4 * k + 1.5, c, ha="right", va="center", fontsize=7, color=CROP_COLORS[c])
fig.text(0.365, 0.45, "+ B $\\times$", fontsize=12, ha="center", va="center")
fig.text(0.65, 0.45, "=", fontsize=14, ha="center", va="center")
fig.subplots_adjust(wspace=0.45)
fig.savefig(OUT / "qubo_small.png", dpi=DPI, bbox_inches="tight", transparent=True)
plt.close(fig)

n_full = np.prod([math.comb(int((sup_f.crop == c).sum()), k) for c, k in quotas_f.items()])
print(f"full instance: {n_full:.2e} valid baskets")
print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
