import numpy as np
from H_operator import Hi

def dVectorFromf( f, F, tSpan ):
    return np.exp(-Hi(f,F,tSpan))

def zVectorFromf( f, F, tSpan):
    """Zero rates. z(0) is the instantaneous rate F(f(0))."""
    H = Hi(f,F,tSpan)
    return np.divide(H, tSpan, out=np.asarray(F(f(tSpan)), dtype=float), where=tSpan > 0)
