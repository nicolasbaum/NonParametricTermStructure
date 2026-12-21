from math import comb, factorial

import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline

from D_operator import Dk


def R1(t, tau, p):
    """Reproducing kernel of W1: int_0^min(t,tau) (t-u)^(p-1) (tau-u)^(p-1) du / (p-1)!^2."""
    a, gap = np.minimum(t, tau), np.abs(t - tau)
    terms = (comb(p-1, k) * gap**(p-1-k) * a**(p+k) / (p+k) for k in range(p))
    return sum(terms) / factorial(p-1)**2


def ksi_k(Fik, f, F, p, tSpan):
    """ksi_k = P1 eta_k, eqs. (24) and (37). Using only the W1 kernel makes the projection exact."""
    values = [Dk(Fik, f, lambda tau: R1(t, tau, p), F, tSpan) for t in tSpan]
    return InterpolatedUnivariateSpline(tSpan, values)


def ksiFuncs(Fi, f, F, p, tSpan):
    return [ksi_k(Fik, f, F, p, tSpan) for Fik in Fi]
