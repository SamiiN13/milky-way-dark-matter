"""Check the analytic halo models against galpy."""
import sys
from pathlib import Path

import numpy as np
import astropy.units as u
from galpy.potential import AnySphericalPotential, NFWPotential, BurkertPotential
from galpy.util import conversion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mwmass.models import NFW, Einasto, Burkert  # noqa: E402

RO, VO = 8.178 * u.kpc, 247.3 * u.km / u.s
R = np.array([1.0, 5.0, 10.0, 20.0, 30.0, 100.0])


def galpy_vc(pot):
    return np.array([pot.vcirc(x * u.kpc, quantity=False) for x in R])


def test_nfw():
    mine = NFW(m200=1.0e12, c=12.0)
    ref = NFWPotential(conc=12.0, mvir=1.0, wrtcrit=True, H=70.0, overdens=200.0, ro=RO, vo=VO)
    assert np.allclose(mine.vcirc(R), galpy_vc(ref), rtol=2e-3)


def test_einasto():
    rho0, h, n = 1.0e8, 12.0, 2.5
    mine = Einasto(np.log10(rho0), h, n)
    msol = conversion.mass_in_msol(VO.value, RO.value)
    hn = h / RO.value
    amp = rho0 * RO.value**3 / msol
    ref = AnySphericalPotential(dens=lambda r: np.exp(-(r / hn) ** (1 / n)), amp=amp, ro=RO, vo=VO)
    assert np.allclose(mine.vcirc(R), galpy_vc(ref), rtol=2e-3)


def test_burkert():
    rho0, r0 = 3.0e7, 8.0
    mine = Burkert(np.log10(rho0), r0)
    dens_unit = conversion.dens_in_msolpc3(VO.value, RO.value) * 1e9
    ref = BurkertPotential(amp=rho0 / dens_unit, a=r0 / RO.value, ro=RO, vo=VO)
    assert np.allclose(mine.vcirc(R), galpy_vc(ref), rtol=2e-3)


if __name__ == "__main__":
    test_nfw(); test_einasto(); test_burkert()
    print("All model checks passed.")
