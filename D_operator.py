from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from sympy import Symbol, diff, lambdify

from H_operator import Hi


@lru_cache(maxsize=None)
def _derivative(F):
    x = Symbol('x')
    return lambdify(x, diff(F(x), x), "numpy")


def Dk(Fik, f0, directionFunc, F, tRangeForBond):
    """Frechet derivative of Nk at f0 applied to directionFunc, eq. (22)."""
    discount = np.exp(-Hi(f0, F, tRangeForBond))
    integrals = cumulative_trapezoid(
        _derivative(F)(f0(tRangeForBond)) * directionFunc(tRangeForBond),
        tRangeForBond,
        initial=0,
    )
    return -np.sum(discount * Fik * integrals)
