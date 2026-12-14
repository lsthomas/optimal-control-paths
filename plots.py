"""Figures of the draft. Each function takes precomputed data and returns a figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline

from solver import zero_gap_angle

FIGURES = Path(__file__).resolve().parent / "figures"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18,
    "legend.frameon": False, "legend.fontsize": 8,
    "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")


def colors(n):
    return plt.cm.viridis(np.linspace(0.1, 0.9, n))


def large_fonts(ax):
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)


def sphere(ax):
    u, v = np.linspace(0, 2 * np.pi, 100), np.linspace(0, np.pi, 60)
    ax.plot_surface(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v)),
                    alpha=0.12, linewidth=0, color="tab:blue")
    a = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(a), np.sin(a), 0 * a, lw=1, color="black")
    for z in [1, -1]:
        ax.scatter(0, 0, z, s=22, color="tab:blue", edgecolor="black")
    ax.text(0, 0, 1.17, r"$\mathbf{s}_N^+$", ha="center", fontsize=8)
    ax.text(0, 0, -1.23, r"$\mathbf{s}_N^-$", ha="center", fontsize=8)
    a = np.linspace(0, 2 * np.pi, 9)[:-1]
    ax.scatter(np.cos(a), np.sin(a), 0 * a, s=25, marker="*", color="gold", edgecolor="black", linewidth=0.5)
    ax.scatter([1, -1], [0, 0], [0, 0], s=40, marker="*", color="gold", edgecolor="black", linewidth=0.5)
    ax.text(1.05, 0, 0.13, r"$\mathbf{s}_{N-1}^+$", fontsize=7)
    ax.text(-1.16, 0, 0.13, r"$\mathbf{s}_{N-1}^-$", fontsize=7)
    t = np.linspace(0, np.pi, 300)
    ax.plot(np.sin(t), 0 * t, np.cos(t), color="black", ls="--", lw=1.3)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=25, azim=35)
    ax.patch.set_alpha(0)
    ax.set_axis_off()


def energy_profiles(results, theories):
    """results: {J0: solve_fb result}, theories: {J0: (C, energy)}; energies shifted so that eps(0) = -1."""
    fig, ax = plt.subplots(figsize=(4.8, 3.55))
    for (J0, r), c in zip(results.items(), colors(len(results))):
        shift = -1 - r.energy[0]
        ax.plot(r.t, r.energy + shift, color=c, lw=1.8, label=rf"$J_0={J0:g}$")
        ax.plot(r.t, theories[J0][1] + shift, color="black", ls=":", lw=1.5)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [Line2D([], [], color="black", ls=":", lw=1.5)], l + ["Theory"], loc="upper right")
    ax.set(xlabel=r"$t$", ylabel=r"$\epsilon(t)$", xlim=(0, r.t[-1]))
    sphere(ax.inset_axes([-0.025, 0.51, 0.38, 0.49], projection="3d"))
    fig.tight_layout()
    return fig


def eigenmodes(r, n_modes=3):
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    N = r.lam.size
    for i in range(N - 1, N - 1 - n_modes, -1):
        ax.plot(r.t, r.modes[:, i], lw=1.8, label=rf"$\lambda_{{{i + 1}}}={r.lam[i]:.3f}$")
    ax.set(xlabel=r"$t$", ylabel=r"$\sigma_\alpha(t)$", xlim=(0, r.t[-1]))
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def control_profiles(profiles):
    """profiles: {Delta: (s, Y)}."""
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    for (D, (s, Y)), c in zip(profiles.items(), colors(len(profiles))):
        ax.plot(s, Y, color=c, lw=1.8, label=rf"$\Delta={D:g}$")
    ax.set(xlabel=r"$s$", ylabel=r"$Y(s)$", xlim=(0, 1), ylim=(0, 11), xticks=[0, 0.5, 1], yticks=[0, 5, 10])
    large_fonts(ax)
    ax.legend(loc="upper right", fontsize=12, handlelength=1.4, labelspacing=0.3)
    fig.tight_layout()
    return fig


def rate_function(q, curves, delta):
    """curves: {That: v(q)}; compared with the Franz-Parisi potential and the That -> infinity limit."""
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    ax.plot(q, delta * (1 - q * q), color=".45", ls="--", lw=1.8, label=r"$\tilde v_{\rm FP}(q)$")
    for (T, v), c in zip(curves.items(), colors(len(curves))):
        ax.plot(q, v, color=c, lw=1.7, label=rf"$\hat T={T:g}$")
    ax.plot(q, np.where(q >= 0, delta * (1 - q * q), delta), color="black", ls=":", lw=2, label=r"$\hat T\to\infty$")
    ax.set(xlabel=r"$q$", ylabel=r"$\tilde v_{\boldsymbol{\tau}}(q)$", xlim=(1, -1), ylim=(0, 2.55 * delta),
           xticks=[1, 0, -1])
    large_fonts(ax)
    ax.legend(loc="upper left", fontsize=12, handlelength=1.4, labelspacing=0.3)
    fig.tight_layout()
    return fig


def crossover(s, curves, kappa, inset=None):
    """curves: {r: mean C(s)}; inset: (s0, Delta grid, C(s0; Delta), gap samples g) or None."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for (r, C), c in zip(curves.items(), colors(len(curves))):
        ax.plot(s, C, color=c, lw=1.8, label=rf"$r={r:g}$")
    w = zero_gap_angle(kappa)
    ax.plot(s, np.cos(w * s), color="0.55", ls="--", lw=1.4, label=r"$r=0$", zorder=1)
    ax.plot([0, 0.25, 0.25, 0.75, 0.75, 1], [1, 1, 0, 0, -1, -1], color="0.55", ls="-.", lw=1.4, label=r"$r\to\infty$", zorder=1)
    ax.set(xlabel=r"$s=t/\hat T$", ylabel=r"$\overline{C}(s,0)$", xlim=(0, 1), ylim=(-1.05, 1.05))
    ax.legend(loc="upper right", fontsize=7.5)
    if inset is not None:
        s0, D, C, g = inset
        logC = CubicSpline(D, np.log(C))
        rr = np.geomspace(1, 200, 40)
        v = np.array([np.where(r * g < D[-1], np.exp(logC(np.minimum(r * g, D[-1]))), 0.0) for r in rr])
        m, e = v.mean(1), v.std(1) / np.sqrt(g.size)
        A = np.mean((m * rr**2)[(rr > 40) & (rr < 120)])
        ins = ax.inset_axes([0.2, 0.16, 0.28, 0.3])
        ins.fill_between(rr, m - e, m + e, color=plt.cm.viridis(0.5), alpha=0.3, lw=0)
        ins.loglog(rr, m, color=plt.cm.viridis(0.5), lw=1.4)
        ins.loglog(rr[rr > 8], 3 * A / rr[rr > 8] ** 2, color="k", ls="--", lw=0.9)
        ins.text(30, 3 * A / 30**2 * 1.6, r"$\propto r^{-2}$", fontsize=7)
        ins.set_xlabel(r"$r$", fontsize=7, labelpad=0)
        ins.set_ylabel(rf"$\overline{{C}}({s0:g},0)$", fontsize=7, labelpad=0)
        ins.tick_params(labelsize=6, pad=1)
        ins.grid(False)
        ins.patch.set_alpha(0.9)
    fig.tight_layout()
    return fig


def finite_size_collapse(s, curves):
    """curves: {N: C(s)}."""
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    for (N, C), c in zip(curves.items(), colors(len(curves))):
        ax.plot(s, C, color=c, lw=1.8, label=rf"$N={N:g}$")
    ax.set(xlabel=r"$s=t/\hat T$", ylabel=r"$C(s,0)$", xlim=(0, 1), ylim=(-1.05, 1.05))
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def pinning(kappas, curves):
    """curves: {Delta: q(kappa)}."""
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    for (D, q), c in zip(curves.items(), colors(len(curves))):
        ax.plot(kappas, q, color=c, lw=1.8, label=rf"$\Delta={D:g}$")
    ax.set(xlabel=r"$\kappa$", ylabel=r"$q(\kappa,\Delta)$", xlim=(kappas[0], kappas[-1]), ylim=(-1.04, 1.04))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.96))
    fig.tight_layout()
    return fig


def kappa_scalings(q, kappa, Delta):
    """Numerical tilt kappa(q) at fixed Delta, with the asymptotic predictions."""
    c_pos, c_neg = plt.cm.viridis([0.15, 0.6])
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    x = np.linspace(5e-4, 0.999, 300)
    ax.semilogy(x, 2 * Delta * x, color=c_pos, lw=1.8, label=r"$2\Delta q$", zorder=3)
    x = np.linspace(-0.999, -5e-4, 600)
    ax.plot(x, 2 * Delta * np.exp(-2 * Delta / 3) / ((1 - x * x) ** (4 / 3) * abs(x) ** (1 / 3)), color=c_neg, lw=1.8,
            label=r"$2\Delta e^{-2\Delta/3}|q|^{-1/3}(1-q^2)^{-4/3}$", zorder=3)
    ax.plot(q, kappa, "o", ms=3.2, mfc="none", mec="black", mew=0.6, label="Numerical", zorder=2)
    ax.set(xlabel=r"$q$", ylabel=r"$\kappa$", xlim=(-1.08, 1.02), ylim=(1e-5, 1e3), xticks=[-1, -0.5, 0, 0.5, 1], yticks=[1e-4, 1e-2, 1, 1e2])
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], loc="lower right", bbox_to_anchor=(1.03, 0), handlelength=1.4, fontsize=7.5)
    fig.tight_layout()
    return fig


BRANCHES = [(r"$q=1$", "tab:orange"), (r"$q=-1$", "tab:blue"), (r"$q=\alpha/2$", "tab:green")]


def branches(alphas, q, cost, Delta, tol=0.05):
    """Scatter of final overlaps and rescaled costs F = cost/Delta of random BVP solutions, by branch."""
    a = np.repeat(np.asarray(alphas)[:, None], q.shape[1], axis=1)
    target = np.stack([np.ones_like(a), -np.ones_like(a), np.where(a <= 2, a / 2, np.inf)], axis=-1)
    dist = np.abs(np.nan_to_num(q, nan=10.0)[..., None] - target)
    branch = np.argmin(dist, axis=-1)
    ok = np.min(dist, axis=-1) <= tol
    x = np.asarray(alphas)

    fig1, ax = plt.subplots(figsize=(4.4, 3.35))
    ax.scatter(a[ok], q[ok], s=10, c=".4", alpha=0.35, edgecolors="none")
    for y, (l, c) in zip([np.ones_like(x), -np.ones_like(x), x / 2], BRANCHES):
        ax.plot(x[y <= 1], y[y <= 1], color=c, lw=1.7, label=l)
    ax.set(xlabel=r"$\alpha=\kappa/\Delta$", ylabel=r"$q=\cos\Theta(1)$", xlim=(x[0], x[-1]), ylim=(-1.05, 1.05))
    ax.legend(loc="center right")
    fig1.tight_layout()

    fig2, ax = plt.subplots(figsize=(4.4, 3.35))
    for i, (y, (l, c)) in enumerate(zip([x, 1 - x, 1 + x * x / 4], BRANCHES)):
        sel = ok & (branch == i)
        ax.scatter(a[sel], cost[sel] / Delta, s=10, c=c, alpha=0.45, edgecolors="none")
        keep = x <= 2 if i == 2 else np.ones_like(x, dtype=bool)
        ax.plot(x[keep], y[keep], color=c, ls="--", lw=1.7, label=l)
    ax.axvline(0.5, color="tab:red", ls=":", lw=1.1)
    ax.set(xlabel=r"$\alpha=\kappa/\Delta$", ylabel=r"$\mathcal{F}$", xlim=(x[0], x[-1]))
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.48))
    fig2.tight_layout()
    return fig1, fig2
