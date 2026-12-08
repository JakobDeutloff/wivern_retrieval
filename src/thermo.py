"""Thermodynamic and radiative conversions (numpy, SI units unless noted)."""
import numpy as np

from src.constants import RD, SIGMA


def air_density(p, t, q):
    """Moist air density p / (Rd Tv), Tv = T (1 + 0.608 q) (kg m-3); p in hPa."""
    return p * 100 / (RD * t * (1 + 0.608 * q))


def theta_e(t, q, p):
    """Equivalent potential temperature (K), Bolton (1980) eq. 43.

    t (K), q specific humidity (kg kg-1), p (hPa).
    """
    r = np.maximum(q, 1e-10) / (1 - q)  # mixing ratio, kg kg-1
    e = p * r / (0.622 + r)  # vapour pressure, hPa
    t_l = 2840 / (3.5 * np.log(t) - np.log(e) - 4.805) + 55  # T at the LCL
    r_g = 1e3 * r  # g kg-1
    return (t * (1000 / p) ** (0.2854 * (1 - 0.28e-3 * r_g))
            * np.exp((3.376 / t_l - 0.00254) * r_g * (1 + 0.81e-3 * r_g)))


def olr_to_tb(olr):
    """IR brightness temperature (K) from OLR (W m-2), TOOCAN 2.08 polynomial.

    Tb = 0.00443828 Tf^2 - 0.543846 Tf + 129.544, Tf = (OLR / sigma)^0.25
    (toocan-python "poly").
    """
    tf = (olr / SIGMA) ** 0.25
    return 0.00443828 * tf**2 - 0.543846 * tf + 129.544
