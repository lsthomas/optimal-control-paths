"""Finite-N forward-backward solver and reduced (Y, Theta) problem for the p=2 spherical model at T=0."""
import warnings
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.integrate import IntegrationWarning, quad, solve_bvp, solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize


# ---------------------------------------------------------------- disorder

def spectrum(N, J0, rng):
    """Ascending eigenvalues of J = W + J0/N 11^T, W a GOE matrix with off-diagonal variance 1/N."""
    A = rng.normal(scale=1 / np.sqrt(2 * N), size=(N, N))
    return np.linalg.eigvalsh(A + A.T + J0 / N)


def top_gap(N, rng):
    """lambda_N - lambda_{N-1} of a GOE matrix, from its tridiagonal representation."""
    d = rng.normal(scale=np.sqrt(2 / N), size=N)
    e = np.sqrt(rng.chisquare(np.arange(N - 1, 0, -1)) / N)
    l = eigh_tridiagonal(d, e, select="i", select_range=(N - 2, N - 1), eigvals_only=True)
    return l[1] - l[0]


# ---------------------------------------------------------------- finite-N forward-backward

@njit(cache=True)
def _sweeps(u, lam, x0, dt, nu):
    """Forward sweep for x=sigma/sqrt(N) at given control u=pi/sqrt(N), backward sweep for the adjoint.

    The forward map is the normalized Euler step in the eigenbasis of J; the backward sweep is its
    exact adjoint, so grad = dt (u - p) is the gradient of the discrete cost
    dt/2 sum |u|^2 + nu x(T).x0.
    """
    n, N = u.shape
    x = np.empty((n + 1, N))
    x[0] = x0
    mu = np.empty(n)
    scale = np.empty(n)
    for k in range(n):
        mu[k] = np.dot(x[k], lam * x[k] + u[k])
        y = x[k] + dt * ((lam - mu[k]) * x[k] + u[k])
        scale[k] = 1 / np.sqrt(np.dot(y, y))
        x[k + 1] = scale[k] * y
    cost = 0.5 * dt * np.sum(u * u) + nu * np.dot(x[n], x0)
    p = -nu * (x0 - np.dot(x0, x[n]) * x[n])
    grad = np.empty_like(u)
    for k in range(n - 1, -1, -1):
        r = np.dot(x[k], p)
        grad[k] = dt * (u[k] - scale[k] * (p - r * x[k]))
        p = scale[k] * ((1 + dt * (lam - mu[k])) * p - dt * (2 * lam * x[k] + u[k]) * r)
        p -= np.dot(p, x[k]) * x[k]
    return cost, grad, x


def solve_fb(lam, That=5.0, nu=10.0, n_steps=500, seed=0, tol=1e-6, max_iter=50000):
    """Optimal path from sigma(0)=sqrt(N) v_N, starting from a random control.

    The damped forward-backward iteration u <- (1-a) u + a p is gradient descent on the discrete
    cost; here the same sweeps feed L-BFGS. Returns times, modes sigma_alpha(t), C(t,0), energy
    density, rate (1/2N) int |pi|^2 and the stationarity residual.
    """
    lam = np.asarray(lam, dtype=float)
    N, dt = lam.size, That / n_steps
    x0 = np.zeros(N)
    x0[-1] = 1.0
    u = np.random.default_rng(seed).normal(scale=np.pi / That / np.sqrt(N), size=(n_steps, N))

    def fun(f):
        c, g, _ = _sweeps(f.reshape(n_steps, N), lam, x0, dt, nu)
        return c, g.ravel()

    res = minimize(fun, u.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iter, maxfun=2 * max_iter, ftol=0, gtol=dt * tol / np.sqrt(N), maxcor=20))
    u = res.x.reshape(n_steps, N)
    _, g, x = _sweeps(u, lam, x0, dt, nu)
    residual = np.max(np.linalg.norm(g, axis=1)) / dt
    return SimpleNamespace(
        t=np.linspace(0, That, n_steps + 1), That=That, nu=nu, lam=lam, modes=np.sqrt(N) * x, C=x[:, -1],
        energy=-0.5 * (x**2) @ lam, rate=0.5 * dt * np.sum(u**2),
        residual=residual, converged=residual < tol, n_iter=res.nit,
    )


# ---------------------------------------------------------------- reduced problem: BVP for (Y, Theta)

def theory(res):
    """Two-mode prediction (C(t,0), energy density) for a finite-N result."""
    lam = res.lam
    _, theta, _ = solve_ytheta(res.nu * res.That, res.That * (lam[-1] - lam[-2]), n_eval=res.t.size, tol=1e-10)
    return np.cos(theta), -0.5 * (lam[-1] * np.cos(theta) ** 2 + lam[-2] * np.sin(theta) ** 2)


def zero_gap_angle(kappa):
    """Theta(1) at Delta=0: the non-trivial root of w = kappa sin w (0 if kappa <= 1)."""
    return brentq(lambda w: w - kappa * np.sin(w), 1e-10, np.pi - 1e-10) if kappa > 1 else 0.0


def _rhs(Delta):
    return lambda s, v: np.array([v[1] - 0.5 * Delta * np.sin(2 * v[0]), Delta * v[1] * np.cos(2 * v[0])])


def solve_ytheta(kappa, Delta, n_eval=1000, n_mesh=500, tol=1e-6, max_nodes=50000):
    """Theta(s), Y(s) on s in [0,1] with Theta(0)=0, Y(1)=kappa sin Theta(1).

    Starts from the Delta=0 solution; if direct collocation fails, continues it in Delta.
    """
    bc = lambda a, b: np.array([a[0], b[1] - kappa * np.sin(b[0])])
    bvp = lambda D, x, y: solve_bvp(_rhs(D), bc, x, y, tol=tol, max_nodes=max_nodes)
    w = zero_gap_angle(kappa)
    x = np.linspace(0, 1, n_mesh)
    sol = bvp(Delta, x, np.vstack([w * x, w + 0.5 * Delta * np.sin(2 * w * x)]))
    if not sol.success:
        D, step = 0.0, 1.0
        sol = bvp(0.0, x, np.vstack([w * x, np.full_like(x, w)]))
        while D < Delta:
            trial = bvp(min(Delta, D + step), sol.x, sol.y)
            if trial.success:
                D, sol, step = min(Delta, D + step), trial, min(1.0, 1.5 * step)
            else:
                step /= 2
                if step < 1 / 128:
                    raise RuntimeError(f"continuation failed at Delta={D:g} (target {Delta:g})")
    s = np.linspace(0, 1, n_eval)
    theta, Y = sol.sol(s)
    return s, theta, Y


def random_bvp_solutions(Delta, alphas, n_init=24, seed=0, n_mesh=200, n_eval=600, tol=1e-5, n_modes=4, amp=0.3):
    """Final overlaps and tilted costs 1/2 int Y^2 + kappa q of BVP solutions from random initial guesses, kappa = alpha Delta."""
    rng = np.random.default_rng(seed)
    x, s = np.linspace(0, 1, n_mesh), np.linspace(0, 1, n_eval)
    k = np.arange(1, n_modes + 1)[:, None] * np.pi
    q = np.full((len(alphas), n_init), np.nan)
    cost = np.full_like(q, np.nan)
    for i, kappa in enumerate(Delta * np.asarray(alphas)):
        bc = lambda a, b: np.array([a[0], b[1] - kappa * np.sin(b[0])])
        for j in range(n_init):
            th_f = rng.uniform(0, np.pi)
            a, b = rng.normal(scale=amp, size=(2, n_modes))
            th = th_f * x + a @ np.sin(k * x)
            Y = th_f + a @ (k * np.cos(k * x)) + 0.5 * Delta * np.sin(2 * th) + Delta * (b @ np.sin(k * x))
            sol = solve_bvp(_rhs(Delta), bc, x, np.vstack([th, Y]), tol=tol, max_nodes=20000)
            if not sol.success:
                continue
            th, Y = sol.sol(s)
            if np.all(np.isfinite(Y)) and abs(Y[-1] - kappa * np.sin(th[-1])) < max(1e-7, 20 * tol):
                q[i, j] = np.cos(th[-1])
                cost[i, j] = 0.5 * np.trapezoid(Y**2, s) + kappa * q[i, j]
    return q, cost


# ---------------------------------------------------------------- reduced problem: fixed endpoint, by quadrature

def _angle_integral(f, theta_f):
    cuts = [0.0, np.pi / 2, theta_f] if theta_f > np.pi / 2 else [0.0, theta_f]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        return sum(quad(f, a, b, epsabs=2e-10, epsrel=2e-10, limit=250)[0] for a, b in zip(cuts, cuts[1:]))


def initial_control(theta_f, Delta):
    """Y(0) = sqrt(u), fixed by int_0^theta_f dphi / sqrt(u + Delta^2/4 sin^2 2phi) = 1."""
    if theta_f <= 0:
        return 0.0
    if Delta == 0:
        return float(theta_f)
    travel = lambda la: _angle_integral(lambda t: 1 / np.hypot(np.exp(la), 0.5 * Delta * np.sin(2 * t)), theta_f) - 1
    lo, hi = -40.0, np.log(max(1.0, Delta, theta_f))
    while travel(lo) < 0:
        lo -= 20
    while travel(hi) > 0:
        hi += 5
    return float(np.exp(brentq(travel, lo, hi, xtol=2e-12, rtol=2e-12)))


def fixed_endpoint_profile(q, Delta, n_eval=1001):
    """s, Theta(s), Y(s) of the optimal path reaching Theta(1) = arccos(q)."""
    theta_f = np.arccos(q)
    s = np.linspace(0, 1, n_eval)
    a = initial_control(theta_f, Delta)
    if Delta == 0:
        return s, theta_f * s, np.full_like(s, theta_f)
    sol = solve_ivp(_rhs(Delta), (0, 1), [0.0, a], t_eval=s,
                    method="DOP853", rtol=2e-10, atol=2e-12, max_step=1 / max(600, n_eval))
    return s, *sol.y


def fixed_endpoint_rate(theta_f, Delta):
    """1/2 int_0^1 Y^2 ds at fixed Theta(1) = theta_f; the rate is this divided by That."""
    if theta_f <= 0:
        return 0.0
    if Delta == 0:
        return 0.5 * theta_f**2
    a = initial_control(theta_f, Delta)

    def f(t):
        drift = 0.5 * Delta * np.sin(2 * t)
        speed = np.hypot(a, drift)
        return 0.5 * (speed + drift) ** 2 / speed

    return _angle_integral(f, theta_f)


def tilt_for_overlap(q, Delta):
    """kappa = Y(1) / sin Theta(1) needed to end at overlap q."""
    theta_f = np.arccos(q)
    a = initial_control(theta_f, Delta)
    drift = Delta * q * np.sqrt(1 - q * q)
    speed = np.hypot(a, drift)
    Y1 = speed + drift if drift >= 0 else a * a / (speed - drift)
    return Y1 / np.sqrt(1 - q * q)


def pinned_overlap(kappas, Delta, n_theta=1201):
    """Overlap minimizing rate + kappa q over a grid of final angles, for each kappa."""
    theta = np.linspace(0, np.pi, n_theta)
    rate = np.array([fixed_endpoint_rate(t, Delta) for t in theta])
    q = np.cos(theta)
    return q[np.argmin(rate[:, None] + q[:, None] * np.asarray(kappas)[None], axis=0)]


# ---------------------------------------------------------------- crossover

def mean_correlation(N, r, kappa, n_real, seed=0, n_eval=1000, tol=1e-4):
    """Disorder average of C(s,0) = cos Theta(s) at That = r N^(2/3), J0 = 0."""
    rng = np.random.default_rng(seed)
    That = r * N ** (2 / 3)
    return np.mean([np.cos(solve_ytheta(kappa, That * top_gap(N, rng), n_eval, tol=tol)[1]) for _ in range(n_real)], axis=0)


def rescaled_gaps(N, M, seed=0):
    """M samples of g_N = N^(2/3) (lambda_N - lambda_{N-1})."""
    rng = np.random.default_rng(seed)
    return N ** (2 / 3) * np.array([top_gap(N, rng) for _ in range(M)])


def correlation_at(s0, Delta, kappa=100):
    """C(s0,0) for one rescaled gap Delta, in high precision (it is exponentially small in Delta).

    s(Theta) is an incomplete elliptic integral; Theta(1) and Theta(s0) are found in the
    variables log(pi - Theta(1)) and log(pi/2 - Theta(s0)).
    """
    import mpmath as mp
    mp.mp.dps = 60
    D, k = mp.mpf(Delta), mp.mpf(kappa)
    s_of = lambda th, Y0: mp.ellipf(2 * th, -(D / (2 * Y0)) ** 2) / (2 * Y0)
    Y0_of = lambda th1: k * mp.sin(th1) * mp.sqrt(1 - 2 * D / k * mp.cos(th1))
    top = float(mp.log(mp.pi / 2))
    z = brentq(lambda z: float(s_of(mp.pi - mp.exp(z), Y0_of(mp.pi - mp.exp(z))) - 1),
               top - 1e-9, -float(D) - 60, xtol=1e-14, rtol=1e-15)
    Y0 = Y0_of(mp.pi - mp.exp(mp.mpf(z)))
    w = brentq(lambda w: float(s_of(mp.pi / 2 - mp.exp(w), Y0) - s0), top - 1e-12, -float(D) - 60, xtol=1e-14, rtol=1e-15)
    return float(mp.sin(mp.exp(mp.mpf(w))))
