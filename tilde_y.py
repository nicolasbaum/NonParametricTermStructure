import numpy as np
from N_operator import Nk
from D_operator import Dk

def tilde_y(P, Fi, f0, tSpan, F):
    """y_k = P_k - N_k f0 + D_k f0, eq. (29). Dropping D_k f0 would penalise the step instead of the curve."""
    return np.array([Pk - Nk(Fik, f0, F, tSpan) + Dk(Fik, f0, f0, F, tSpan) for Pk, Fik in zip(P, Fi)])
