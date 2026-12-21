"""Run with `python test_fit.py` or pytest."""
import datetime
import os

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

from argentina_2026.bonds import BONARES, GLOBALES
from fit import fit, gcv, solve_cd
from main import F, loadBonds
from YTM import YTMCalculator

XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calendars.xlsx')


def penaltyRoot(t, p):
    """W with |W x|^2 = min int (f^(p))^2 over all f through x: linear (p=1) or natural cubic spline (p=2)."""
    h = np.diff(t)
    slopes = np.diff(np.eye(len(t)), axis=0) / h[:, None]
    if p == 1:
        return np.sqrt(h)[:, None] * slopes
    R = np.diag((h[:-1] + h[1:])/3) + np.diag(h[1:-1]/6, 1) + np.diag(h[1:-1]/6, -1)
    return solve_triangular(cholesky(R, lower=True), np.diff(slopes, axis=0), lower=True)


def directMinimum(P, Fi, t, f0, p, lam):
    """Minimise the objective over the grid values of f, using none of the solver's code."""
    h = np.diff(t)
    # C @ g is the cumulative trapezoid of g
    C = np.zeros((len(t), len(t)))
    for i, hi in enumerate(h):
        C[i+1:, i] += hi/2
        C[i+1:, i+1] += hi/2
    W = np.sqrt(len(P)*lam) * penaltyRoot(t, p)
    fun = lambda x: np.r_[Fi @ np.exp(-C @ x**2) - P, W @ x]
    jac = lambda x: np.vstack([-(Fi * np.exp(-C @ x**2)) @ C * (2*x), W])
    sol = least_squares(fun, np.full(len(t), f0), jac=jac, x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return sol.x, lambda x: np.sum(fun(x)**2)


def test_fit_minimises_the_paper_objective():
    P, Fi, t, durations, *_ = loadBonds(XLSX)
    P, Fi = P/durations, Fi/durations[:, None]
    # For p=2 and lam=0.1 there is a second local minimum where f changes sign, so stay above it
    for p, lam in ((1, 0.6), (1, 0.1), (2, 0.6), (2, 0.3)):
        f, _ = fit(P, Fi, t, F, np.sqrt(0.08), p, lam)
        expected, objective = directMinimum(P, Fi, t, np.sqrt(0.08), p, lam)
        assert np.ptp(expected) > 0.01  # not a flat curve
        np.testing.assert_allclose(f(t), expected, atol=1e-4, err_msg=f'p={p}, lam={lam}')
        np.testing.assert_allclose(objective(f(t)), objective(expected), rtol=1e-6)


def test_gcv_uses_the_influence_matrix_of_the_solver():
    rng = np.random.default_rng(0)
    B, T, y = rng.normal(size=(8, 8)), rng.normal(size=(8, 2)), rng.normal(size=8)
    Sigma = B @ B.T
    for lam in (0.01, 1, 100):
        def fitted(v):
            c, d = solve_cd(Sigma, T, lam, v)
            return T @ d + Sigma @ c
        A = np.array([fitted(e) for e in np.eye(8)]).T
        expected = np.mean((y - fitted(y))**2) / (1 - np.trace(A)/8)**2
        np.testing.assert_allclose(gcv(Sigma, T, y, lam), expected)


def test_ytm_counts_calendar_days():
    calc = YTMCalculator(calcDate=datetime.date(2018, 9, 12), yearConvention=365)
    payment = {np.datetime64('2019-09-12'): 100}
    assert abs(calc.calculate(payment, 100*np.exp(-0.1)) - 0.1) < 1e-9


def test_argentina_2026_cashflows_match_published_values():
    # Outstanding principal plus accrued interest on 2026-12-22, as published by docta.com.ar
    published = {'AO27': 100.37, 'AO28': 100.37, 'AL29': 60.28, 'AO29': 100.37, 'AN29': 100.40, 'AL30': 64.22,
                 'AL35': 101.89, 'AE38': 102.29, 'AL41': 101.60, 'GD29': 60.27, 'GD30': 64.22, 'GD35': 101.86,
                 'GD38': 102.25, 'GD41': 101.58, 'GD46': 92.60}
    for bond, (flows, principal, accrued) in {**BONARES, **GLOBALES}.items():
        assert abs(principal + accrued - published[bond]) < 0.04, bond


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
