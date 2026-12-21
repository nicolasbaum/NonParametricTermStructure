"""Fits the MATLAB toolbox example (F.txt, T.txt, all prices at 100)."""
import numpy as np
from matplotlib import pyplot as plt

from calculate_r import zVectorFromf
from fit import fit

F = lambda x: x**2
Fi = np.genfromtxt('F.txt')
tSpan = np.genfromtxt('T.txt')
P = np.full(len(Fi), 100.0)

f, _ = fit(P, Fi, tSpan, F, f0=np.sqrt(0.0800625), p=1, lam=5)
plt.plot(tSpan, zVectorFromf(f, F, tSpan), 'g')
plt.show()
