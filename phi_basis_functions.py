import math

import numpy as np


def getPhiBasisFunctions(p):
    """Basis t^j/j!, j=0..p-1, of W0, eq. (36)."""
    return [lambda t, j=j: np.power(t, j) / math.factorial(j) for j in range(p)]
