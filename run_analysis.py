"""Estimate the Milky Way's mass from its rotation curve.

Fits three dark matter halo models (NFW, Einasto, Burkert) to the Gaia DR3
rotation curve of Jiao et al. (2023), with the baryon contribution of
de Salas et al. (2019). For each model it finds the best fit, samples the
parameter uncertainties with MCMC, and finds the lowest and highest total
mass the data still allow. Figures go to figures/, numbers to results/.

Run:  python run_analysis.py
"""

import json
import sys
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2 as chi2_dist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mwmass.fitting import (MODELS, Data, best_fit, chisq, derived_m200,  # noqa: E402
                            fit_probability, mass_limit, run_mcmc,
                            simulated_annealing)
from mwmass.models import G, M_BARYON, m200_total  # noqa: E402

SEED = 42
P_LEVELS = [0.1, 0.01]
COLORS = {"NFW": "#1f77b4", "Einasto": "#d62728", "Burkert": "#2ca02c", "baryon": "#7f7f7f"}
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})


def load_data():
    table = np.genfromtxt(ROOT / "data" / "rc_mw_jiao23.txt", names=True)
    v_bary = np.load(ROOT / "data" / "v_bary_J23.npy")
    r_plot = np.linspace(0.1, 30, 300)
    v_bary_plot = np.load(ROOT / "data" / "v_bary_b2_plot.npy")
    return Data(table["R"], table["Vc"], table["eVc"], v_bary), r_plot, v_bary_plot


def plot_data(data, r_plot, vb_plot):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(data.r, data.v, yerr=data.ev, fmt="o", ms=4, color="k", capsize=2,
                label="Milky Way (Gaia DR3, Jiao et al. 2023)")
    ax.plot(r_plot, vb_plot, color=COLORS["baryon"], lw=2,
            label=r"Baryons only (stars + gas, $0.61\times10^{11}\,M_\odot$)")
    ax.set(xlim=(0, 30), ylim=(0, 260), xlabel="Distance from Galactic centre R [kpc]",
           ylabel=r"Circular speed $v_c$ [km s$^{-1}$]",
           title="Stars orbit too fast for the visible mass alone")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "1_data_vs_baryons.png")
    plt.close(fig)


def plot_best_fits(data, r_plot, vb_plot, results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (name, res) in zip(axes, results.items()):
        halo = MODELS[name].build(np.array(res["best_fit"]["theta"]))
        v_dm = halo.vcirc(r_plot)
        ax.errorbar(data.r, data.v, yerr=data.ev, fmt="o", ms=3.5, color="k", capsize=2, label="Data")
        ax.plot(r_plot, vb_plot, color=COLORS["baryon"], lw=1.5, ls="--", label="Baryons")
        ax.plot(r_plot, v_dm, color=COLORS[name], lw=1.5, ls=":", label=f"{name} dark matter")
        ax.plot(r_plot, np.sqrt(vb_plot**2 + v_dm**2), color=COLORS[name], lw=2.2, label="Total")
        bf = res["best_fit"]
        ax.set_title(f"{name}:  $M_{{200}}$ = {bf['m200'] / 1e11:.2f}"
                     r"$\times10^{11}M_\odot$" + "\n"
                     rf"$\chi^2$/dof = {bf['chisq_per_dof']:.2f},  p = {bf['p']:.2f}", fontsize=9.5)
        ax.set(xlim=(0, 30), ylim=(0, 260), xlabel="R [kpc]")
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel(r"$v_c$ [km s$^{-1}$]")
    fig.tight_layout()
    fig.savefig(FIG / "2_best_fits.png")
    plt.close(fig)


def plot_m200_posteriors(m200_samples):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bins = np.linspace(1.5, 10, 120)
    for name, m in m200_samples.items():
        ax.hist(m / 1e11, bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                color=COLORS[name], label=name)
        ax.hist(m / 1e11, bins=bins, density=True, histtype="step", color=COLORS[name], lw=1.2)
    ax.axvspan(1.99 - 0.08, 1.99 + 0.08, color="orange", alpha=0.4,
               label="Jiao et al. 2023 (Einasto)")
    ax.axvline(8.0, color="purple", ls="--", lw=1.2, label="Eilers et al. 2019 (Gaia DR2)")
    ax.set(xlabel=r"Total Milky Way mass $M_{200}$ [$10^{11}\,M_\odot$]",
           ylabel="Posterior density", title="Mass estimate depends strongly on the halo model")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "3_m200_posteriors.png")
    plt.close(fig)


def plot_enclosed_mass(chains, data):
    radii = np.logspace(0, np.log10(300), 80)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rng = np.random.default_rng(SEED)
    for name, chain in chains.items():
        spec = MODELS[name]
        sub = chain[rng.choice(len(chain), 1500, replace=False)]
        masses = np.array([spec.build(t).mass(radii) + M_BARYON_ENCLOSED(radii) for t in sub])
        lo, med, hi = np.percentile(masses, [16, 50, 84], axis=0)
        ax.fill_between(radii, lo / 1e11, hi / 1e11, color=COLORS[name], alpha=0.25)
        ax.plot(radii, med / 1e11, color=COLORS[name], lw=2, label=name)
    ax.axvspan(data.r.min(), data.r.max(), color="k", alpha=0.08, label="Range covered by data")
    ax.set(xscale="log", yscale="log", xlim=(1, 300), ylim=(0.3, 20),
           xlabel="Radius r [kpc]", ylabel=r"Enclosed mass $M(<r)$ [$10^{11}\,M_\odot$]",
           title="Models agree where there is data, diverge beyond it")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "4_enclosed_mass.png")
    plt.close(fig)


def M_BARYON_ENCLOSED(r):
    """Baryon mass inside r, estimated from the baryon rotation curve
    (M = v^2 r / G, a spherical approximation) out to 30 kpc, and the full
    baryon mass beyond. Only used for the enclosed-mass plot."""
    r = np.asarray(r, dtype=float)
    r_grid = np.linspace(0.1, 30, 300)
    vb = np.load(ROOT / "data" / "v_bary_b2_plot.npy")
    m_grid = np.minimum(vb**2 * r_grid / G, M_BARYON)
    return np.where(r >= 30, M_BARYON, np.interp(r, r_grid, m_grid))


def plot_corner(name, chain):
    spec = MODELS[name]
    fig = corner.corner(chain, labels=spec.labels, quantiles=[0.16, 0.5, 0.84],
                        show_titles=True, title_fmt=".3f", color=COLORS[name],
                        title_kwargs={"fontsize": 9})
    fig.suptitle(f"{name} parameter posterior (MCMC)", y=1.02)
    fig.savefig(FIG / f"5_corner_{name.lower()}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    data, r_plot, vb_plot = load_data()
    plot_data(data, r_plot, vb_plot)

    results, chains, m200_samples = {}, {}, {}
    for name, spec in MODELS.items():
        print(f"\n=== {name} ===")
        dof = data.n - spec.n_params

        theta, c2 = best_fit(spec, data, seed=SEED)
        m200, r200 = m200_total(spec.build(theta))
        sa_theta, sa_c2 = simulated_annealing(spec, data, seed=SEED)
        print(f"best fit chi2 = {c2:.2f} (simulated annealing: {sa_c2:.2f}), "
              f"M200 = {m200:.3g}, R200 = {r200:.0f} kpc")

        chain, chain_c2, sampler = run_mcmc(spec, data, theta, n_steps=8000, burn=2000, seed=SEED)
        tau = sampler.get_autocorr_time(quiet=True)
        m_s, r_s = derived_m200(spec, chain, seed=SEED)
        chains[name], m200_samples[name] = chain, m_s
        q = np.percentile(m_s, [16, 50, 84])
        print(f"MCMC M200 = {q[1]:.3g} (+{q[2] - q[1]:.2g} / -{q[1] - q[0]:.2g})")

        # Mass in the range the data actually cover (robust across models)
        r_edge = float(data.r.max())
        m_edge = np.array([spec.build(t).mass(r_edge) for t in chain[::10]]) + M_BARYON_ENCLOSED(r_edge)
        qe = np.percentile(m_edge, [16, 50, 84])

        limits = {}
        rng = np.random.default_rng(SEED)
        sub = chain[rng.choice(len(chain), 400, replace=False)]
        sub_c2 = np.array([chisq(t, spec, data) for t in sub])
        sub_m = np.array([m200_total(spec.build(t))[0] for t in sub])
        for p in P_LEVELS:
            ok = sub_c2 <= chi2_dist.isf(p, dof)
            if not ok.any():
                limits[str(p)] = None
                print(f"p >= {p}: no parameters fit this well")
                continue
            order = np.argsort(np.where(ok, sub_m, np.nan))
            valid = order[: ok.sum()]
            hi = mass_limit(spec, data, p, [sub[i] for i in valid[-6:]], maximize=True)
            lo = mass_limit(spec, data, p, [sub[i] for i in valid[:6]], maximize=False)
            limits[str(p)] = {"min_m200": lo["m200"], "max_m200": hi["m200"],
                              "max_theta": hi["theta"].tolist(), "min_theta": lo["theta"].tolist()}
            print(f"p >= {p}: M200 between {lo['m200']:.3g} and {hi['m200']:.3g}")

        results[name] = {
            "param_names": spec.param_names,
            "best_fit": {"theta": theta.tolist(), "chisq": c2, "dof": dof,
                         "chisq_per_dof": c2 / dof, "p": fit_probability(c2, dof),
                         "m200": m200, "r200_kpc": r200,
                         "aic": c2 + 2 * spec.n_params,
                         "bic": c2 + spec.n_params * np.log(data.n),
                         "simulated_annealing_chisq": sa_c2},
            "mcmc": {"m200_median": q[1], "m200_16": q[0], "m200_84": q[2],
                     "r200_median_kpc": float(np.median(r_s)),
                     "mass_within_data_median": qe[1], "mass_within_data_16": qe[0],
                     "mass_within_data_84": qe[2], "r_data_edge_kpc": r_edge,
                     "params_16_50_84": np.percentile(chain, [16, 50, 84], axis=0).T.tolist(),
                     "acceptance": float(np.mean(sampler.acceptance_fraction)),
                     "autocorr_steps": tau.tolist()},
            "mass_limits": limits,
        }
        plot_corner(name, chain)

    plot_best_fits(data, r_plot, vb_plot, results)
    plot_m200_posteriors(m200_samples)
    plot_enclosed_mass(chains, data)

    with open(RES / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    write_summary(results)
    print("\nDone. Figures in figures/, numbers in results/.")


def write_summary(results):
    """A markdown table of the main numbers, pasted into the README."""
    lines = ["| Model | χ²/dof | p | M200, best fit [10¹¹ M☉] | M200, MCMC 68% [10¹¹ M☉] "
             "| R200 [kpc] | Allowed M200 at p ≥ 0.01 [10¹¹ M☉] | BIC |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        bf, mc, lim = r["best_fit"], r["mcmc"], r["mass_limits"].get("0.01")
        rng_txt = f"{lim['min_m200'] / 1e11:.2f} – {lim['max_m200'] / 1e11:.2f}" if lim else "none"
        lines.append(
            f"| {name} | {bf['chisq_per_dof']:.2f} | {bf['p']:.2f} | {bf['m200'] / 1e11:.2f} | "
            f"{mc['m200_median'] / 1e11:.2f} (+{(mc['m200_84'] - mc['m200_median']) / 1e11:.2f} / "
            f"−{(mc['m200_median'] - mc['m200_16']) / 1e11:.2f}) | {mc['r200_median_kpc']:.0f} | "
            f"{rng_txt} | {bf['bic']:.1f} |")
    lines += ["", "| Model | Mass inside 26.5 kpc (edge of the data), MCMC 68% [10¹¹ M☉] |",
              "|---|---|"]
    for name, r in results.items():
        mc = r["mcmc"]
        lines.append(f"| {name} | {mc['mass_within_data_median'] / 1e11:.2f} "
                     f"(+{(mc['mass_within_data_84'] - mc['mass_within_data_median']) / 1e11:.2f} / "
                     f"−{(mc['mass_within_data_median'] - mc['mass_within_data_16']) / 1e11:.2f}) |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
