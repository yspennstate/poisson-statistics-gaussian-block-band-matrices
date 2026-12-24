"""Draws the two data figures of the paper from the files written by sim.py.

fig_points.pdf  one sample of rescaled eigenvalues near zero for each block size
fig_pairs.pdf   empirical pair correlation of the rescaled eigenvalues

Usage: python3 figures.py   (run in the folder that holds points_W*.npy)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif",
                            "mathtext.fontset": "cm", "font.size": 9})

N = 4096
CASES = [(8, "black", "o"), (64, "black", "s"), (512, "black", "^")]
R0 = 1.8      # pair counting: centres with |z| < R0
RMAX = 1.5    # pair counting: largest distance
WIDTH = 0.1


def load(W):
    return np.load("points_W%d.npy" % W)


def points_figure():
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.35), sharex=True, sharey=True)
    for ax, (W, colour, marker) in zip(axes, CASES):
        z = load(W)[0]
        z = z[abs(z) < 3.2]
        ax.scatter(z.real, z.imag, s=11, c=colour, marker=marker, linewidths=0)
        ax.add_patch(plt.Circle((0, 0), 3.2, fill=False, color="black", lw=0.5))
        ax.set_aspect("equal")
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-3.4, 3.4)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_title(r"$W=%d$,  $N/W^2=%s$" % (W, {8: "64", 64: "1", 512: "1/64"}[W]),
                     fontsize=9)
        for side in ax.spines.values():
            side.set_color("black")
            side.set_linewidth(0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig("fig_points.pdf")
    plt.close(fig)


def pairs_figure():
    edges = np.arange(0, RMAX + WIDTH / 2, WIDTH)
    mid = (edges[:-1] + edges[1:]) / 2
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    r = np.linspace(0, RMAX, 200)
    ax.plot(r, np.ones_like(r), color="black", lw=1.0, ls="--")
    ax.plot(r, 1 - np.exp(-np.pi * r ** 2), color="black", lw=1.0, ls=":")
    ax.text(0.03, 1.04, "Poisson: $1$", color="black")
    ax.text(0.62, 0.50, r"Ginibre: $1-e^{-\pi r^2}$", color="black")
    for W, colour, marker in CASES:
        pts = load(W)
        reach = abs(pts).max(axis=1)
        counts = np.zeros((len(pts), len(mid)))
        centres = np.zeros(len(pts))
        for s, z in enumerate(pts):
            inner = np.nonzero(abs(z) < R0)[0]
            centres[s] = len(inner)
            for i in inner:
                dist = abs(np.delete(z, i) - z[i])
                counts[s] += np.histogram(dist, bins=edges)[0]

        def estimate(c, n, size):
            rho = n / (size * np.pi * R0 ** 2)
            return c / (size * rho ** 2 * np.pi * R0 ** 2 * area)

        size = len(pts)
        rho = centres.sum() / (size * np.pi * R0 ** 2)
        g = estimate(counts.sum(axis=0), centres.sum(), size)
        # jackknife over samples for the standard error of each bin
        leave = np.array([estimate(counts.sum(axis=0) - counts[s],
                                   centres.sum() - centres[s], size - 1)
                          for s in range(size)])
        se = np.sqrt((size - 1) / size * ((leave - leave.mean(axis=0)) ** 2).sum(axis=0))
        ax.errorbar(mid, g, yerr=se, color=colour, marker=marker, ms=4.5, lw=0.9,
                    mfc="white" if W == 8 else "black",
                    elinewidth=0.8, capsize=2, label="$W=%d$" % W)
        print("W", W, "samples", len(pts), "density", round(float(rho), 4),
              "smallest reach", round(float(reach.min()), 3),
              "needed", R0 + RMAX)
        print("  g", np.round(g, 3).tolist())
        print("  se", np.round(se, 3).tolist())
    ax.set_xlim(0, RMAX)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("distance $r$")
    ax.set_ylabel("pair correlation")
    ax.legend(frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig("fig_pairs.pdf")
    plt.close(fig)


if __name__ == "__main__":
    points_figure()
    pairs_figure()
