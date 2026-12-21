import datetime

import matplotlib.pyplot as plt
import numpy as np

from bondcalendar import BondCalendarLoader
from calculate_r import dVectorFromf
from fit import fit
from YTM import YTMCalculator, bondYTMfromZeroDiscount

CALC_DATE = datetime.date(2018, 8, 31)  # the prices in calendars.xlsx were committed that day
DAYS_IN_YEAR = 365.25
F = lambda x: x**2


def loadBonds(path='calendars.xlsx'):
    """Returns prices, payments, time grid, durations, yields and maturities, sorted by maturity."""
    loader = BondCalendarLoader(path)
    calendars = loader.getCalendarList()
    bondPrices = loader.getBondPrices()
    tSpan, Fi = calendars.getPaymentMatrix(CALC_DATE, DAYS_IN_YEAR)
    ytmCalc = YTMCalculator(calcDate=CALC_DATE, yearConvention=DAYS_IN_YEAR)
    durations, yields, maturities = ytmCalc.getDurationsYTMsAndMaturities(sorted(calendars.calendars), bondPrices)
    return bondPrices['Price'].to_numpy(copy=True), Fi, tSpan, durations, yields, maturities


def run(p, lam):
    P, Fi, tSpan, durations, yields, maturities = loadBonds()
    # Weights 1/duration^2, section 4.2
    f, lam = fit(P/durations, Fi/durations[:, None], tSpan, F, f0=np.sqrt(0.08), p=p, lam=lam)

    discounts = dVectorFromf(f, F, tSpan)
    errors = Fi @ discounts - P
    print(f'lambda = {lam:.4g}, price RMSE = {np.sqrt(np.mean(errors**2)):.4f}')
    print('price errors:', errors.round(2))

    fittedYields = [bondYTMfromZeroDiscount(Fik, tSpan, discounts) for Fik in Fi]
    plt.figure()
    plt.plot(maturities, yields, 'ro-', label='Market yields')
    plt.plot(maturities, fittedYields, 'bs-', label='Yields from the fitted zero curve')
    plt.xlabel('Bond Maturity (years)')
    plt.ylabel('Yield to Maturity')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    run(p=1, lam=0.6)
