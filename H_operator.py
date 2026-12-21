from scipy.integrate import cumulative_trapezoid


def Hi(f, F, tRangeForBond):
    return cumulative_trapezoid(F(f(tRangeForBond)), tRangeForBond, initial=0)
