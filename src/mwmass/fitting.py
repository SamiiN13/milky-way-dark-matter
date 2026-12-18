"""Fitting tools: chi-square, best fits, simulated annealing, MCMC and mass limits."""

from dataclasses import dataclass, field

import emcee
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2 as chi2_dist

from .models import NFW, Burkert, Einasto, m200_total, total_vcirc


@dataclass
class ModelSpec:
    """How to build a halo from a parameter vector, with names and bounds."""

    name: str
    build: callable
    param_names: list
    lower: np.ndarray
    upper: np.ndarray
    start: np.ndarray
    labels: list = field(default_factory=list)

    @property
    def n_params(self):
        return len(self.param_names)

    def in_bounds(self, theta):
        return np.all(theta > self.lower) and np.all(theta < self.upper)


MODELS = {
    "NFW": ModelSpec(
        name="NFW",
        build=lambda t: NFW(m200=10.0 ** t[0], c=t[1]),
        param_names=["log10_M200_dm", "c"],
        labels=[r"$\log_{10} M_{200,\rm DM}$", r"$c$"],
        lower=np.array([10.0, 1.0]),
        upper=np.array([13.5, 50.0]),
        start=np.array([11.5, 15.0]),
    ),
    "Einasto": ModelSpec(
        name="Einasto",
        build=lambda t: Einasto(log_rho0=t[0], h=t[1], n=t[2]),
        param_names=["log10_rho0", "h_kpc", "n"],
        labels=[r"$\log_{10}\rho_0$", r"$h$ [kpc]", r"$n$"],
        lower=np.array([4.0, 0.01, 0.2]),
        upper=np.array([12.0, 200.0, 10.0]),
        start=np.array([7.5, 10.0, 1.0]),
    ),
    "Burkert": ModelSpec(
        name="Burkert",
        build=lambda t: Burkert(log_rho0=t[0], r0=t[1]),
        param_names=["log10_rho0", "r0_kpc"],
        labels=[r"$\log_{10}\rho_0$", r"$r_0$ [kpc]"],
        lower=np.array([5.0, 0.5]),
        upper=np.array([10.0, 100.0]),
        start=np.array([7.5, 10.0]),
    ),
}


@dataclass
class Data:
    r: np.ndarray
    v: np.ndarray
    ev: np.ndarray
    v_baryon: np.ndarray

    @property
    def n(self):
        return len(self.r)


def residuals(theta, spec, data):
    halo = spec.build(theta)
    return (total_vcirc(halo, data.r, data.v_baryon) - data.v) / data.ev


def chisq(theta, spec, data):
    return float(np.sum(residuals(theta, spec, data) ** 2))


def fit_probability(chi2_value, dof):
    """Probability of a chi-square at least this large if the model were right.

    Same as the workshop's gammaincc(dof/2, chi2/2).
    """
    return float(chi2_dist.sf(chi2_value, dof))


def best_fit(spec, data, n_starts=40, seed=0):
    """Least-squares fit from many random starting points; keep the best."""
    rng = np.random.default_rng(seed)
    starts = [spec.start] + [rng.uniform(spec.lower, spec.upper) for _ in range(n_starts)]
    best = None
    for x0 in starts:
        try:
            res = least_squares(residuals, x0, args=(spec, data),
                                bounds=(spec.lower, spec.upper), x_scale="jac")
        except (ValueError, FloatingPointError):
            continue
        if not np.all(np.isfinite(res.fun)):
            continue
        c2 = float(np.sum(res.fun**2))
        if best is None or c2 < best[1]:
            best = (res.x, c2)
    return best


def simulated_annealing(spec, data, n_iter=5000, step_max=0.15, step_min=0.01, seed=0):
    """The workshop's method, rewritten: random steps that shrink as the
    'temperature' T cools; worse steps are sometimes accepted early on so
    the search does not get stuck."""
    rng = np.random.default_rng(seed)
    cur = spec.start.copy()
    cur_c2 = chisq(cur, spec, data)
    best, best_c2 = cur.copy(), cur_c2
    span = spec.upper - spec.lower
    for i in range(n_iter):
        T = 1 - i / n_iter + 1e-6
        step = step_min + (step_max - step_min) * T
        prop = cur + rng.uniform(-1, 1, spec.n_params) * step * span * 0.1
        if not spec.in_bounds(prop):
            continue
        c2 = chisq(prop, spec, data)
        if np.exp(min(0.0, -(c2 - cur_c2) / T)) > rng.uniform():
            cur, cur_c2 = prop, c2
            if c2 < best_c2:
                best, best_c2 = prop.copy(), c2
    return best, best_c2


def run_mcmc(spec, data, theta0, n_walkers=32, n_steps=4000, burn=1500, thin=5, seed=0):
    """Sample the parameters with emcee, using flat priors inside the bounds."""

    def log_prob(theta):
        if not spec.in_bounds(theta):
            return -np.inf
        c2 = chisq(theta, spec, data)
        return -0.5 * c2 if np.isfinite(c2) else -np.inf

    rng = np.random.default_rng(seed)
    span = spec.upper - spec.lower
    p0 = theta0 + 1e-3 * span * rng.standard_normal((n_walkers, spec.n_params))
    p0 = np.clip(p0, spec.lower + 1e-6 * span, spec.upper - 1e-6 * span)
    sampler = emcee.EnsembleSampler(n_walkers, spec.n_params, log_prob)
    sampler.random_state = np.random.RandomState(seed).get_state()  # reproducible
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    logp = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    return chain, -2 * logp, sampler


def derived_m200(spec, chain, max_samples=4000, seed=0):
    """Total M200 (baryons + dark matter) and R200 for posterior samples."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(chain), size=min(max_samples, len(chain)), replace=False)
    out = []
    for theta in chain[idx]:
        try:
            out.append(m200_total(spec.build(theta)))
        except ValueError:
            continue
    m, r = np.array(out).T
    return m, r


def mass_limit(spec, data, p_min, candidates, maximize=True):
    """Largest (or smallest) total M200 the model allows while the fit
    probability stays at or above p_min. The workshop's 'highest mass'
    exercise, solved with a constrained optimiser instead of random search."""
    dof = data.n - spec.n_params
    chi2_max = chi2_dist.isf(p_min, dof)
    sign = -1.0 if maximize else 1.0

    def objective(theta):
        try:
            return sign * np.log10(m200_total(spec.build(theta))[0])
        except ValueError:
            return 1e3

    cons = {"type": "ineq", "fun": lambda t: chi2_max - chisq(t, spec, data)}
    bounds = list(zip(spec.lower, spec.upper))
    best = None
    for x0 in candidates:
        res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                       constraints=[cons], options={"maxiter": 300, "ftol": 1e-10})
        theta = res.x
        if chisq(theta, spec, data) > chi2_max * 1.0001 or not np.isfinite(res.fun):
            continue
        if best is None or res.fun < best[1]:
            best = (theta, res.fun)
    if best is None:
        return None
    theta = best[0]
    m, r = m200_total(spec.build(theta))
    c2 = chisq(theta, spec, data)
    return {"theta": theta, "m200": m, "r200": r, "chisq": c2,
            "p": fit_probability(c2, dof)}
