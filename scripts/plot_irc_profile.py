"""The IRC energy profile with the TS and both minima drawn above it.

Reads a Planck --json result of `calculation irc` or `tsirc` and writes an SVG:
E - E_TS (kcal/mol) against the mass-weighted arc length s (amu^1/2 Bohr),
backward to the left. The TS and each direction's minimized endpoint are drawn
as ball-and-stick projections onto the TS's principal plane, every structure
first aligned onto the TS (mass-weighted Kabsch), so all three share one view.

    python scripts/plot_irc_profile.py RESULTS_JSON OUT.svg [--masses C=12.011,...]

Used for docs/irc_hcn_profile.svg (tests/inputs/regression/geometry/hcn_hnc_tsirc_631gd.hfinp).
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HARTREE_KCAL = 627.509474
BOHR_ANGSTROM = 0.529177210903
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}  # src/lookup/elements.cpp
RADIUS = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}  # covalent, Angstrom
# Neutral element fills, kept apart from the data line's blue; every atom carries its symbol.
FILL = {1: "#ffffff", 6: "#4a4a4a", 7: "#9c9c9c", 8: "#d9d9d9"}
INK, INK2, LINE, SURFACE = "#191919", "#666666", "#257de0", "#ffffff"


def kabsch(x, ref, w):
    cx, cr = (w[:, None] * x).sum(0) / w.sum(), (w[:, None] * ref).sum(0) / w.sum()
    u, _, vt = np.linalg.svd((w[:, None] * (x - cx)).T @ (ref - cr))
    d = np.sign(np.linalg.det(u @ vt))
    return (x - cx) @ (u @ np.diag([1, 1, d]) @ vt) + cr


def draw_molecule(ax, xy, z, title):
    """Ball and stick: solid bonds below 1.15 x the covalent sum, dashed (partial) below 1.45 x."""
    n = len(z)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(xy[i] - xy[j])
            ref = RADIUS[z[i]] + RADIUS[z[j]]
            if d < 1.45 * ref:
                ax.plot(*zip(xy[i], xy[j]), color=INK2, lw=2.0, ls="-" if d < 1.15 * ref else (0, (2, 2)),
                        solid_capstyle="round", zorder=1)
    for p, zi in zip(xy, z):
        r = 0.16 if zi == 1 else 0.26
        ax.add_patch(plt.Circle(p, r, facecolor=FILL[zi], edgecolor=INK2, lw=1.0, zorder=2))
        ax.text(*p, SYMBOL[zi], ha="center", va="center", fontsize=8 if zi == 1 else 9,
                color=SURFACE if zi == 6 else INK, zorder=3)
    ax.set_title(title, fontsize=9, color=INK, pad=2)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("out")
    args = ap.parse_args()
    r = json.load(open(args.json))
    z = np.array(r["atomic_numbers"])
    m = np.array([MASS[a] for a in z])
    pts = sorted(r["irc"], key=lambda p: p["arc"])
    ts = next(p for p in r["irc"] if p["direction"] == 0)
    e_ts = ts["energy"]
    s = np.array([p["arc"] for p in pts])
    de = (np.array([p["energy"] for p in pts]) - e_ts) * HARTREE_KCAL

    # One view for all structures: aligned onto the TS, projected onto its principal plane.
    x_ts = np.array(ts["coordinates_bohr"]) * BOHR_ANGSTROM
    centred = x_ts - x_ts.mean(0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:2]
    project = lambda x: (kabsch(x, x_ts, m) - x_ts.mean(0)) @ axes.T  # noqa: E731

    fig = plt.figure(figsize=(7.2, 4.6), facecolor=SURFACE)
    ax = fig.add_axes([0.11, 0.12, 0.85, 0.52])
    ax.plot(s, de, color=LINE, lw=2.0, zorder=2)
    ax.axhline(0.0, color="#d9d9d9", lw=1.0, zorder=1)
    ax.set_xlabel("s, mass-weighted arc length from the TS  (amu$^{1/2}$ Bohr)", color=INK2, fontsize=9)
    ax.set_ylabel("E − E$_{TS}$  (kcal/mol)", color=INK2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)

    # Direct labels: the barrier height seen from each minimum.
    marks = [(ts, "TS")]
    for end in r["irc_endpoints"]:
        side = [p for p in pts if p["direction"] == end["direction"]]
        far = max(side, key=lambda p: abs(p["arc"]))["arc"] if side else 0.0  # the path's end
        marks.append((dict(end, arc=far), None))
    # The TS and each path end, marked on the curve (the minima are drawn above).
    for p, _ in marks:
        ax.plot(p["arc"], (p["energy"] - e_ts) * HARTREE_KCAL if p is ts else
                de[np.argmin(np.abs(s - p["arc"]))], "o", ms=8, color=LINE, markeredgecolor=SURFACE,
                markeredgewidth=2.0, zorder=4)

    # Structures above the curve, at their arc lengths.
    lo, hi = ax.get_xlim()
    for p, title in marks:
        frac = (p["arc"] - lo) / (hi - lo)
        left = min(max(0.11 + 0.85 * frac - 0.09, 0.08), 0.96 - 0.18)  # kept inside the figure
        sub = fig.add_axes([left, 0.68, 0.18, 0.28])
        xy = project(np.array(p["coordinates_bohr"]) * BOHR_ANGSTROM)
        formula = "".join(SYMBOL[a] for a in z)
        if title is None:  # name a minimum by its connectivity: the heavy atom bonded to H
            h = int(np.where(z == 1)[0][0])
            near = min((i for i in range(len(z)) if i != h), key=lambda i: np.linalg.norm(xy[i] - xy[h]))
            title = f"{'HNC' if z[near] == 7 else 'HCN'} minimum" if formula == "CNH" else "minimum"
            title += f"\n{(p['energy'] - e_ts) * HARTREE_KCAL:+.1f} kcal/mol"
        else:
            title += f"\nE = {e_ts:.6f} Eh"
        draw_molecule(sub, xy, z, title)
        sub.set_xlim(-2.0, 2.0)
        sub.set_ylim(-1.3, 1.3)
    fig.savefig(args.out, format="svg", facecolor=SURFACE)


if __name__ == "__main__":
    main()
