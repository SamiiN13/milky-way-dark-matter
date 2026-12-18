# Milky Way Dark Matter: Weighing the Galaxy from Its Rotation Curve

This project estimates the total mass of the Milky Way from how fast its stars orbit. It fits three dark matter halo models to a measured rotation curve, estimates the uncertainty in each mass with MCMC, and shows how much the answer depends on which model you choose.

![Best fits for the three halo models](figures/2_best_fits.png)

## The idea in plain words

If you know how fast something orbits and how far it is from the centre, gravity tells you how much mass is inside the orbit. Stars far from the Milky Way's centre orbit at around 200 km/s. The stars and gas we can see are nowhere near heavy enough to hold them at that speed.

![Data vs baryons](figures/1_data_vs_baryons.png)

The extra mass is dark matter. Its shape isn't directly observable, so we try different mathematical shapes (halo models), adjust each one until it matches the measured speeds, and read off the total mass.

## What this project does

1. **Fits three halo models** to 18 rotation-curve points from Gaia DR3 (Jiao et al. 2023), with the visible-matter contribution from de Salas et al. (2019):
   - **NFW**: the standard halo shape from cosmological simulations, with a dense cusp at the centre
   - **Einasto**: a more flexible 3-parameter shape, the model Jiao et al. used
   - **Burkert**: a halo with a flat-density core (added beyond the original workshop exercise)
2. **Finds the best fit** by minimising chi-square, using least-squares from 40 random starting points. It also reruns the workshop's simulated annealing method as a cross-check.
3. **Estimates uncertainties with MCMC** (`emcee`, 32 walkers × 8,000 steps), giving a full probability distribution for every parameter and for the total mass.
4. **Finds the lowest and highest mass each model allows** while the fit stays acceptable (fit probability p ≥ 0.01). It uses a constrained optimiser instead of a random search.
5. **Computes R200 and M200 properly**: R200 is the radius where the average density is 200 times the critical density of the Universe. It's found with a root finder and includes both dark matter and baryons.
6. **Checks the maths**: each halo model is written analytically in NumPy, and `tests/test_models.py` verifies all three against the `galpy` library.

## Results

| Model | χ²/dof | p | M200, best fit [10¹¹ M☉] | M200, MCMC 68% [10¹¹ M☉] | R200 [kpc] | Allowed M200 at p ≥ 0.01 [10¹¹ M☉] | BIC |
|---|---|---|---|---|---|---|---|
| NFW | 1.49 | 0.09 | 6.84 | 6.76 (+0.68 / −0.62) | 181 | 5.25 – 9.32 | 29.6 |
| Einasto | 0.09 | 1.00 | 2.05 | 2.07 (+0.10 / −0.07) | 122 | 1.81 – 6.86 | 10.0 |
| Burkert | 1.12 | 0.33 | 5.39 | 5.42 (+0.34 / −0.32) | 168 | 4.30 – 6.85 | 23.7 |

The Einasto result, **2.07 × 10¹¹ M☉ inside 122 kpc**, reproduces the published value of 1.99 ± 0.08 × 10¹¹ M☉ inside 121 kpc from Jiao et al. (2023).

![Posterior distributions of M200](figures/3_m200_posteriors.png)

### What the results show

**1. The total mass depends heavily on the model.** All three models fit the data, but their total masses differ by more than a factor of three, from about 2 to 7 × 10¹¹ M☉. Each model's error bar is small, so the real uncertainty comes from the choice of model, not the measurements.

**2. The data constrain the inner Galaxy well, and the outer halo hardly at all.** Inside 26.5 kpc, where the measurements stop, all models agree much more closely:

| Model | Mass inside 26.5 kpc [10¹¹ M☉] |
|---|---|
| NFW | 2.37 ± 0.06 |
| Einasto | 2.04 (+0.07 / −0.06) |
| Burkert | 2.34 ± 0.05 |

Beyond that radius, each model extends the curve in its own way. M200 is defined at 120–180 kpc, far past the last data point, so it's mostly an extrapolation.

![Enclosed mass vs radius](figures/4_enclosed_mass.png)

**3. Einasto fits best, but suspiciously well.** Its χ²/dof of 0.09 is far below 1, which a correct model with correct error bars would rarely produce. The most likely reason is that the published error bars include systematic uncertainties and are larger than pure measurement noise. So the BIC preference for Einasto should be read with caution.

**4. Einasto's best fit has a sharply cut-off halo.** Its shape index n ≈ 0.45 makes the density fall off very steeply, so almost no dark matter lies beyond about 30 kpc. That's why it gives a light Milky Way. Data at larger radii, for example from halo stars or satellite galaxies, would be needed to tell the models apart.

### Parameter posteriors (MCMC)

| NFW | Einasto | Burkert |
|---|---|---|
| ![](figures/5_corner_nfw.png) | ![](figures/5_corner_einasto.png) | ![](figures/5_corner_burkert.png) |

## Method details

- **Chi-square:** χ² = Σ [(v_model − v_obs) / σ]², where v_model = √(v_baryon² + v_dark matter²).
- **Fit probability:** the chance of a χ² at least this large if the model were correct, with dof = 18 − number of parameters. It's the same as `gammaincc(dof/2, χ²/2)` from the workshop.
- **MCMC:** flat priors inside physical bounds (see `src/mwmass/fitting.py`). The chains run for over 70 autocorrelation times after burn-in.
- **Model comparison:** AIC and BIC are saved in `results/results.json`. BIC penalises Einasto's extra parameter but still favours it.
- **Units and constants:** kpc, km/s and M☉; G = 4.30091 × 10⁻⁶ kpc (km/s)² / M☉; H₀ = 70 km/s/Mpc for the critical density, matching galpy's convention.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py      # about 20 seconds; writes figures/ and results/
python tests/test_models.py # checks the halo models against galpy
```

## Project structure

```
data/                 rotation curve (Jiao et al. 2023) and baryon curve (de Salas et al. 2019)
src/mwmass/models.py  NFW, Einasto and Burkert halos; R200 and M200
src/mwmass/fitting.py chi-square, best fit, simulated annealing, MCMC, mass limits
run_analysis.py       runs everything and makes the figures
tests/test_models.py  checks the models against galpy
figures/              plots
results/              results.json and summary.md
```

## Credits

- Built on the exercise from the **Introduction to Astrophysics Research** workshop (Dhaka, January 2025), taught by **Istiak Akib** (LIRA, Paris Observatory). The rotation-curve data files and the baryon curve were provided in that workshop. This repository is my own extended implementation.
- Rotation curve: Jiao, Y. et al. (2023), *Detection of the Keplerian decline in the Milky Way rotation curve*, A&A 678, A208.
- Baryon model: de Salas, P. F. et al. (2019), *On the estimation of the local dark matter density using the rotation curve of the Milky Way*, JCAP 10, 037.
- Comparison value: Eilers, A.-C. et al. (2019), ApJ 871, 120.
- Halo models: Navarro, Frenk & White (1997); Einasto (1965); Burkert (1995).

**Author:** Samiha Nowshin · [GitHub](https://github.com/SamiiN13) · [LinkedIn](https://www.linkedin.com/in/samiha-nowshin-327837385)
