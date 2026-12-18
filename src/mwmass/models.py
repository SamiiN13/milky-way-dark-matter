"""Dark matter halo models and Milky Way rotation-curve helpers.

All quantities use kpc, km/s and solar masses (M_sun).
Each halo model is written analytically with NumPy/SciPy, so a full fit
runs in seconds. `tests/test_models.py` checks them against galpy.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma, gammainc

# Gravitational constant in kpc (km/s)^2 / M_sun
G = 4.30091e-6

# Critical density of the Universe for H0 = 70 km/s/Mpc, in M_sun / kpc^3.
# H0 = 70 km/s/Mpc = 0.07 km/s/kpc. Same convention as galpy's NFW "mvir".
H0 = 0.07
RHO_CRIT = 3 * H0**2 / (8 * np.pi * G)  # ~136 M_sun/kpc^3

# Total baryonic mass of the Milky Way (stars + gas), de Salas et al. 2019
M_BARYON = 0.61e11


def nfw_m200_c_to_rhos_rs(m200, c):
    """Convert an NFW halo's (M200, concentration) to (rho_s, r_s)."""
    r200 = (3 * m200 / (4 * np.pi * 200 * RHO_CRIT)) ** (1 / 3)
    rs = r200 / c
    m_of_c = np.log1p(c) - c / (1 + c)
    rhos = m200 / (4 * np.pi * rs**3 * m_of_c)
    return rhos, rs


@dataclass
class Halo:
    """Base class: subclasses define the enclosed dark matter mass M(<r)."""

    def mass(self, r):
        raise NotImplementedError

    def vcirc(self, r):
        r = np.asarray(r, dtype=float)
        return np.sqrt(G * self.mass(r) / r)


@dataclass
class NFW(Halo):
    """Navarro-Frenk-White halo: rho = rho_s / [(r/rs)(1 + r/rs)^2].

    Parameters: m200 (dark matter mass inside R200, M_sun) and c (concentration).
    """

    m200: float
    c: float

    def mass(self, r):
        rhos, rs = nfw_m200_c_to_rhos_rs(self.m200, self.c)
        x = np.asarray(r) / rs
        return 4 * np.pi * rhos * rs**3 * (np.log1p(x) - x / (1 + x))


@dataclass
class Einasto(Halo):
    """Einasto halo: rho = rho0 * exp[-(r/h)^(1/n)].

    Same form as the workshop. Parameters: log10 of rho0 (M_sun/kpc^3),
    h (scale length, kpc) and n (shape index).
    """

    log_rho0: float
    h: float
    n: float

    def mass(self, r):
        rho0 = 10.0**self.log_rho0
        s = (np.asarray(r) / self.h) ** (1 / self.n)
        total = 4 * np.pi * rho0 * self.h**3 * self.n * gamma(3 * self.n)
        return total * gammainc(3 * self.n, s)


@dataclass
class Burkert(Halo):
    """Burkert (cored) halo: rho = rho0 r0^3 / [(r + r0)(r^2 + r0^2)].

    Parameters: log10 of rho0 (M_sun/kpc^3) and r0 (core radius, kpc).
    Added beyond the workshop as a cored alternative to the cuspy NFW.
    """

    log_rho0: float
    r0: float

    def mass(self, r):
        rho0 = 10.0**self.log_rho0
        x = np.asarray(r) / self.r0
        return (2 * np.pi * rho0 * self.r0**3
                * (np.log1p(x) + 0.5 * np.log1p(x**2) - np.arctan(x)))


def total_vcirc(halo, r, v_baryon):
    """Circular speed from baryons and dark matter added in quadrature."""
    return np.sqrt(v_baryon**2 + halo.vcirc(r) ** 2)


def r200_total(halo, m_baryon=M_BARYON):
    """Radius where the mean density of baryons + dark matter is 200 x critical.

    Assumes all baryons sit well inside R200 (true: the disc ends near 30 kpc,
    R200 is over 100 kpc). Solved with a root finder instead of a grid search.
    """

    def excess(r):
        mean_density = (halo.mass(r) + m_baryon) / (4 / 3 * np.pi * r**3)
        return mean_density - 200 * RHO_CRIT

    return brentq(excess, 1.0, 2000.0)


def m200_total(halo, m_baryon=M_BARYON):
    """Total Milky Way mass (baryons + dark matter) inside R200, in M_sun."""
    r200 = r200_total(halo, m_baryon)
    return halo.mass(r200) + m_baryon, r200
