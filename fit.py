import warnings

import numpy as np
from scipy.interpolate import interp1d

from calculate_T import getT
from calculate_ksi import ksiFuncs
from calculate_sigma import getSigma
from N_operator import Nk
from phi_basis_functions import getPhiBasisFunctions
from tilde_y import tilde_y

LAMBDAS = np.exp(np.linspace(-5, 10, 1000))  # same range as fitting_toolbox/private/find_min.m


def influence(Sigma, T, lam):
    """I - A(lam) = N lam Q2 (Q2' M Q2)^-1 Q2', eq. (43)."""
    N, p = T.shape
    Q2 = np.linalg.qr(T, 'complete')[0][:, p:]
    M = Sigma + N*lam*np.eye(N)
    return N*lam * Q2 @ np.linalg.solve(Q2.T @ M @ Q2, Q2.T)


def gcv(Sigma, T, y, lam):
    """V(lam), eq. (45), on the linearised residuals."""
    IminusA = influence(Sigma, T, lam)
    return len(y) * np.sum((IminusA @ y)**2) / np.trace(IminusA)**2


def bestLambda(Sigma, T, y):
    best = np.argmin([gcv(Sigma, T, y, lam) for lam in LAMBDAS])
    if best in (0, len(LAMBDAS)-1):
        warnings.warn(f'GCV has no interior minimum, using the bound lambda={LAMBDAS[best]:.3g}')
    return LAMBDAS[best]


def solve_cd(Sigma, T, lam, y):
    """Eqs. (31)-(32), written so that T'c = 0 holds exactly."""
    c = influence(Sigma, T, lam) @ y / (len(y)*lam)
    d = np.linalg.lstsq(T, y - Sigma @ c - len(y)*lam*c, rcond=None)[0]
    return c, d


def fit(P, Fi, tSpan, F, f0, p, lam=None, tol=1e-10, maxIter=100):
    """
    Minimise sum_k (N_k f - P_k)^2 + N lam int (f^(p))^2 by damped Gauss-Newton, section 4.1.
    f0 is a constant starting value. lam=None selects lambda by GCV on every iteration.
    Stops when the predicted relative decrease of the objective is below tol. Returns (f, lambda).
    """
    if tSpan[0] != 0:
        raise ValueError('tSpan must start at t=0')
    N = len(P)
    asFunction = lambda values: interp1d(tSpan, values)
    residuals = lambda f: np.array([Nk(Fik, f, F, tSpan) for Fik in Fi]) - P

    values = np.full(len(tSpan), float(f0))
    f = asFunction(values)
    penalty = 0.0  # int (f^(p))^2, zero for the constant start
    for _ in range(maxIter):
        ksi = ksiFuncs(Fi, f, F, p, tSpan)
        T = getT(p, Fi, f, F, tSpan)
        Sigma = getSigma(Fi, f, ksi, F, tSpan)
        y = tilde_y(P, Fi, f, tSpan, F)
        res = residuals(f)
        stepLambda = bestLambda(Sigma, T, y) if lam is None else lam
        c, d = solve_cd(Sigma, T, stepLambda, y)

        target = sum(dj*phi(tSpan) for dj, phi in zip(d, getPhiBasisFunctions(p))) \
            + sum(ck*ksik(tSpan) for ck, ksik in zip(c, ksi))
        step = target - values

        # T'c = 0 gives <target, h> = c'(D h), so the penalty along the step is known exactly.
        Df = y + res
        cross, targetPenalty = c @ Df, c @ Sigma @ c
        penaltyAt = lambda a: (1-a)**2*penalty + 2*a*(1-a)*cross + a**2*targetPenalty
        weight = N*stepLambda
        objective = res @ res + weight*penalty
        slope = 2*res @ (T @ d + Sigma @ c - Df) + 2*weight*(cross - penalty)

        if -slope <= tol*objective:
            if values.min() < 0 < values.max():
                warnings.warn('f changes sign, so F(f) may have a spurious zero. Try a larger lambda or p=1')
            return f, stepLambda

        # The 0.25 rejects full steps that overshoot, which would converge very slowly
        a = 1.0
        while True:
            trial = asFunction(values + a*step)
            r = residuals(trial)
            if r @ r + weight*penaltyAt(a) <= objective + 0.25*a*slope:
                break
            a /= 2
            if a < 1e-10:
                raise RuntimeError('Line search failed to decrease the objective')
        values, f, penalty = values + a*step, trial, penaltyAt(a)
    raise RuntimeError(f'No convergence in {maxIter} iterations (last step {np.max(np.abs(step)):.2g})')
