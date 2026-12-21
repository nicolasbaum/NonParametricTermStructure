"""
Zero curves for the Argentine hard-dollar sovereigns, one per governing law, on the closes of 2026-12-21.
Prices in prices.csv come from https://data912.com/live/arg_bonds. Run with `python argentina_2026/curve.py`.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bondcalendar import Calendar, ListOfCalendars
from bonds import BONARES, GLOBALES, SETTLE
from calculate_r import dVectorFromf
from fit import fit
from YTM import YTMCalculator

F = lambda x: x**2
QUOTES = pd.read_csv(os.path.join(HERE, 'prices.csv'), index_col='bond')


def load(universe, suffix):
    """Bonds sorted by maturity. suffix D: local (MEP) dollars, C: cable dollars."""
    cals = [Calendar(pd.DataFrame({'Date': np.array(list(fl), dtype='datetime64[ns]'), 'Total': list(fl.values())}), n)
            for n, (fl, *_) in universe.items()]
    cals = ListOfCalendars(cals)
    order = sorted(cals.calendars)
    prices = QUOTES.loc[[c.bondName for c in order], [suffix]].set_axis(['Price'], axis=1)
    t, Fi = cals.getPaymentMatrix(SETTLE)
    dur, ytm, mat = YTMCalculator(calcDate=SETTLE, yearConvention=365.25).getDurationsYTMsAndMaturities(order, prices)
    return [c.bondName for c in order], prices.Price.to_numpy(copy=True), t, Fi, dur, ytm, mat


def curve(universe, suffix, p, lam):
    names, P, t, Fi, dur, ytm, mat = load(universe, suffix)
    f, lam = fit(P/dur, Fi/dur[:, None], t, F, f0=np.sqrt(np.median(ytm)), p=p, lam=lam)
    return dict(names=names, P=P, t=t, Fi=Fi, dur=dur, ytm=ytm, mat=mat, f=f, lam=lam,
                discount=dVectorFromf(f, F, t), model=Fi @ dVectorFromf(f, F, t))


def annual(y):
    return 100*np.expm1(y)


def main():
    # GCV has an interior minimum for the Globales only, so both curves use that lambda
    globales = curve(GLOBALES, 'D', p=1, lam=None)
    bonares = curve(BONARES, 'D', p=1, lam=globales['lam'])
    sets = [('Globales (NY law)', '#2a78d6', globales), ('Bonares (Argentine law)', '#eb6834', bonares)]
    ink, muted, grid, surface = '#0b0b0b', '#52514e', '#e1e0d9', '#fcfcfb'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': grid, 'xtick.color': muted, 'ytick.color': muted,
                         'axes.labelcolor': muted, 'figure.facecolor': surface, 'axes.facecolor': surface})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4))
    T = np.arange(0.25, 19.51, 0.05)
    bondRows = []
    offsets = {'AL29': (-34, 0), 'GD29': (-34, -10), 'GD30': (9, -4), 'AN29': (9, 3), 'AO29': (9, -11), 'AO28': (-36, 2)}
    for label, color, c in sets:
        keep = T <= c['t'][-1]
        z = annual(-np.log(np.interp(T, c['t'], c['discount']))/T)
        left.plot(T[keep], z[keep], color=color, lw=2, label=label)
        modelYtm = [YTMCalculator(calcDate=SETTLE, yearConvention=365.25).calculate(
            {np.datetime64(SETTLE) + np.timedelta64(round(ti*365.25), 'D'): x for ti, x in zip(c['t'], row) if x}, m)
            for row, m in zip(c['Fi'], c['model'])]
        right.scatter(c['mat'], annual(c['ytm']), s=60, color=color, label=f'{label}, market', zorder=3)
        right.scatter(c['mat'], annual(np.array(modelYtm)), s=75, marker='D', facecolor='none', edgecolor=color, lw=1.6,
                      label=f'{label}, fitted', zorder=4)
        for i, n in enumerate(c['names']):
            y, m = annual(c['ytm'][i]), annual(modelYtm[i])
            right.plot([c['mat'][i]]*2, [y, m], color=color, lw=1)
            right.annotate(n, (c['mat'][i], y), offsets.get(n, (8, 3)), textcoords='offset points', color=ink, fontsize=9)
            bondRows.append(dict(bond=n, law=label, price=c['P'][i], fitted=round(c['model'][i], 2),
                                 price_error=round(c['model'][i]-c['P'][i], 2), ytm=round(y, 2), fitted_ytm=round(m, 2),
                                 duration=round(c['dur'][i], 2)))
    left.set(title='Fitted zero rates', xlabel='Years', ylabel='Effective annual rate, %', ylim=(0, 20), xlim=(0, 20))
    right.set(title='Yield to maturity: market and fitted', xlabel='Years to maturity', ylim=(0, 20), xlim=(0, 21.5))
    for ax in (left, right):
        ax.title.set_color(ink)
        ax.grid(axis='y', color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.legend(frameon=False, loc='lower right', labelcolor=ink)
    fig.suptitle('Argentine hard-dollar sovereigns, MEP dollar closes of 21 December 2026', color=ink, x=0.5)
    fig.tight_layout()
    print(f"lambda {globales['lam']:.3g}")
    print(pd.DataFrame(bondRows).to_string(index=False))
    plt.show()


if __name__ == '__main__':
    main()
