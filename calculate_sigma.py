import numpy as np

from D_operator import Dk


def getSigma(Fi, f0, listOfksiFuncs, F, tSpan):
    """Sigma_ij = <ksi_i, ksi_j> = D_i ksi_j, eq. (35)."""
    return np.array([[Dk(Fik, f0, ksi, F, tSpan) for ksi in listOfksiFuncs] for Fik in Fi])
