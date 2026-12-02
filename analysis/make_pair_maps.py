"""Most and least covarying supplier pairs: map + yield series, written to figures/slides/.

    map_high.png, series_high.png   the pair with the highest covariance
    map_low.png,  series_low.png    the pair with the "smallest" covariance (see LOW below)

Region outlines are IBGE meshes (servicodados.ibge.gov.br/api/v3/malhas), cached in analysis/geo/.
Run from the repository root:  python analysis/make_pair_maps.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

import common as L

HERE = Path(__file__).resolve().parent
OUT = L.ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

INSTANCE = "full"   # "small" | "medium" | "full" (86 suppliers)
LOW = "zero"        # "zero": covariance closest to 0 (uncorrelated) | "negative": most negative covariance
MIN_YEARS = 25      # only pairs with at least this many common years
DPI = 300

CROP_COLORS = {"beans": "#257de0", "maize": "#f47230", "cassava": "#00b894"}
CROP_PT = {"beans": "feijão", "maize": "milho", "cassava": "mandioca"}
INK, GREY, LAND, HILITE = "#2b2b2b", "#9a9a9a", "#eceff1", "#c62f30"

# ----------------------------------------------------------------------------- pick the pairs
_, _, sup, dev = L.load_instance(INSTANCE)
Y = dev.T                                      # years x suppliers
cov, cor = Y.cov(min_periods=MIN_YEARS), Y.corr(min_periods=MIN_YEARS)
iu = np.triu_indices(len(cov), 1)
pairs = pd.DataFrame({"a": cov.index[iu[0]], "b": cov.index[iu[1]], "cov": cov.to_numpy()[iu],
                      "r": cor.to_numpy()[iu]}).dropna()
high = pairs.loc[pairs["cov"].idxmax()]
low = pairs.loc[pairs["cov"].abs().idxmin()] if LOW == "zero" else pairs.loc[pairs["cov"].idxmin()]
for name, p in [("high", high), ("low", low)]:
    print(f"{name}: {p.a} ({sup.microregion[p.a]}) vs {p.b} ({sup.microregion[p.b]})  cov={p['cov']:.4f}  r={p.r:.3f}")

# ----------------------------------------------------------------------------- geometry
def rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.asarray(poly[0]) for poly in polys]  # outer rings only


def centroid(rs):
    r = max(rs, key=len); x, y = r[:, 0], r[:, 1]
    a = x * np.roll(y, -1) - np.roll(x, -1) * y
    return np.array([((x + np.roll(x, -1)) * a).sum(), ((y + np.roll(y, -1)) * a).sum()]) / (3 * a.sum())


def load(name):
    return {f["properties"]["codarea"]: rings(f["geometry"]) for f in json.load(open(HERE / "geo" / name))["features"]}


uf = load("br_uf.json")
micro = load("micro_25.json") | load("micro_26.json")


def draw(ax, shapes, **kw):
    for rs in shapes.values():
        for r in rs:
            ax.add_patch(Polygon(r, closed=True, **kw))


# ----------------------------------------------------------------------------- figures
def map_fig(p, path):
    ids = [p.a, p.b]; codes = [str(sup.ibge_code[i]) for i in ids]
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    draw(ax, {k: v for k, v in uf.items() if k not in ("25", "26")}, facecolor="#f7f7f7", edgecolor="#d0d0d0", lw=0.6)
    draw(ax, micro, facecolor=LAND, edgecolor="white", lw=0.6)
    draw(ax, {k: uf[k] for k in ("25", "26")}, facecolor="none", edgecolor=GREY, lw=1.0)
    draw(ax, {c: micro[c] for c in set(codes)}, facecolor=HILITE, alpha=0.25, edgecolor=HILITE, lw=1.4)
    same = codes[0] == codes[1]
    for k, (i, c) in enumerate(zip(ids, codes)):
        xy = centroid(micro[c]) + (np.array([(-0.09 if k == 0 else 0.09), 0]) if same else 0)
        ax.scatter(*xy, s=70, color=CROP_COLORS[sup.crop[i]], edgecolor="white", lw=1.2, zorder=5)
    uniq = list(dict.fromkeys(codes)); cy = {c: centroid(micro[c])[1] for c in uniq}
    for c in uniq:   # the northern region gets its label above, the southern one below
        up = len(uniq) > 1 and cy[c] == max(cy.values())
        nm = sup.microregion[ids[codes.index(c)]]
        ax.annotate(nm, centroid(micro[c]), xytext=(-8 if len(uniq) > 1 else 0, 11 if up else -14),
                    textcoords="offset points", ha="right" if len(uniq) > 1 else "center",
                    va="bottom" if up else "top", fontsize=9, color=INK, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)
    ax.text(-38.0, -6.75, "PB", color=GREY, fontsize=11, weight="bold", ha="center")
    ax.text(-37.6, -8.75, "PE", color=GREY, fontsize=11, weight="bold", ha="center")
    ax.set_xlim(-41.5, -34.6); ax.set_ylim(-9.6, -5.9); ax.set_aspect(1 / np.cos(np.radians(7.7)))
    ax.axis("off")
    # inset: Brazil with the zoom box
    ins = ax.inset_axes([0.0, 0.56, 0.24, 0.44])
    draw(ins, uf, facecolor="#e2e5e8", edgecolor="white", lw=0.3)
    draw(ins, {k: uf[k] for k in ("25", "26")}, facecolor=GREY, edgecolor="white", lw=0.3)
    ins.add_patch(plt.Rectangle((-41.5, -9.6), 6.9, 3.7, fill=False, ec=HILITE, lw=1))
    ins.set_xlim(-74, -34); ins.set_ylim(-34, 6); ins.set_aspect(1); ins.axis("off")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", transparent=True); plt.close(fig)


def series_fig(p, path):
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    used = set()
    for i, ls in [(p.a, "-"), (p.b, "-")]:
        col = CROP_COLORS[sup.crop[i]] if sup.crop[i] not in used else INK
        used.add(sup.crop[i])
        ax.plot(dev.columns, dev.loc[i], color=col, lw=2, ls=ls, marker="o", ms=2.5,
                label=f"{sup.crop[i]} ({CROP_PT[sup.crop[i]]}), {sup.microregion[i]}")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axhline(L.THR, color=HILITE, lw=1, ls="--")
    ax.text(dev.columns[-1] + 0.5, L.THR, "loss 50%", color=HILITE, fontsize=8, va="center")
    ax.set_ylabel("yield deviation\nfrom trend", fontsize=9)
    ax.set_xlim(dev.columns[0] - 0.5, dev.columns[-1] + 0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", transparent=True); plt.close(fig)


for name, p in [("high", high), ("low", low)]:
    map_fig(p, OUT / f"map_{name}.png")
    series_fig(p, OUT / f"series_{name}.png")

# ----------------------------------------------------------------------------- values for the slide
for name, p in [("high", high), ("low", low)]:
    ma, mb = sup.microregion[p.a], sup.microregion[p.b]
    cap = (f"{sup.crop[p.a]} vs {sup.crop[p.b]}, {ma}" if ma == mb
           else f"{sup.crop[p.a]}, {ma} vs {sup.crop[p.b]}, {mb}")
    print(f"{name}: {cap}   r = {p.r:.2f}   cov = {p['cov']:.3f}")
print("wrote", ", ".join(f.name for f in sorted(OUT.glob("*_high.png")) + sorted(OUT.glob("*_low.png"))))
