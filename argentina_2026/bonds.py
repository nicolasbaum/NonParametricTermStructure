"""Remaining cashflows per 100 of original face. Terms: Decreto 676/2020 annex, Res. Conj. 62/2025, 11/2026, 16/2026, 44/2026."""
import calendar
import datetime as dt

SETTLE = dt.date(2026, 12, 22)  # T+1 from the 2026-12-21 close
D = dt.date


def semis(first, last):
    """9 January / 9 July dates from first to last."""
    out, d = [], first
    while d <= last:
        out.append(d)
        d = D(d.year, 7, 9) if d.month == 1 else D(d.year+1, 1, 9)
    return out


def days360(a, b):
    return (b.year-a.year)*360 + (b.month-a.month)*30 + min(b.day, 30) - min(a.day, 30)


def restructured(steps, amort):
    """steps: [(until, annual rate %)], amort: {date: principal}. Returns ({date: payment}, principal, accrued)."""
    flows, outstanding, start = {}, 100.0, D(2024, 1, 9)
    for d in semis(D(2024, 7, 9), max(amort)):
        rate = next(r for until, r in steps if start < until)
        if d >= SETTLE:
            if start <= SETTLE:
                principal = outstanding
                accrued = outstanding*rate/100*days360(start, SETTLE)/360
            flows[d] = outstanding*rate/200 + amort.get(d, 0)
        outstanding -= amort.get(d, 0)
        start = d
    assert abs(outstanding) < 1e-9
    return flows, principal, accrued


def equal(first, last):
    dates = semis(first, last)
    return {d: 100/len(dates) for d in dates}


def bullet(rate, dates, last_paid):
    c = rate*round(days360(dates[0], dates[1])/30)/12
    flows = {d: c for d in dates}
    flows[dates[-1]] += 100
    return flows, 100.0, rate*days360(last_paid, SETTLE)/360


def monthEnds(last):
    # Month ends; the resolutions use the last business day, at most 3 days earlier
    out, y, m = [], 2026, 12
    while (y, m) < (last.year, last.month):
        out.append(D(y, m, 30 if (y, m) == (2026, 12) else calendar.monthrange(y, m)[1]))
        y, m = (y, m+1) if m < 12 else (y+1, 1)
    return out + [last]


END = D(2100, 1, 1)
T2029 = lambda: restructured([(END, 1.0)], equal(D(2025, 1, 9), D(2029, 7, 9)))
T2030 = lambda: restructured([(D(2027, 7, 9), .75), (END, 1.75)],
                             {D(2024, 7, 9): 4.0, **{d: 8.0 for d in semis(D(2025, 1, 9), D(2030, 7, 9))}})
T2035 = lambda: restructured([(D(2024, 7, 9), 3.625), (D(2027, 7, 9), 4.125), (D(2028, 7, 9), 4.75), (END, 5.0)],
                             equal(D(2031, 1, 9), D(2035, 7, 9)))
T2038 = lambda: restructured([(D(2024, 7, 9), 4.25), (END, 5.0)], equal(D(2027, 7, 9), D(2038, 1, 9)))
T2041 = lambda: restructured([(D(2029, 7, 9), 3.5), (END, 4.875)], equal(D(2028, 1, 9), D(2041, 7, 9)))
T2046 = lambda: restructured([(D(2024, 7, 9), 3.625), (D(2027, 7, 9), 4.125), (D(2028, 7, 9), 4.375), (END, 5.0)],
                             equal(D(2025, 1, 9), D(2046, 7, 9)))
NOV30 = D(2026, 11, 30)
GLOBALES = {'GD29': T2029(), 'GD30': T2030(), 'GD35': T2035(), 'GD38': T2038(), 'GD41': T2041(), 'GD46': T2046()}
BONARES = {
    'AO27': bullet(6, monthEnds(D(2027, 10, 29)), NOV30), 'AO28': bullet(6, monthEnds(D(2028, 10, 31)), NOV30),
    'AL29': T2029(), 'AO29': bullet(6, monthEnds(D(2029, 10, 31)), NOV30),
    'AN29': bullet(6.5, [D(y, m, 30) for y in (2027, 2028, 2029) for m in (5, 11)], NOV30),
    'AL30': T2030(), 'AL35': T2035(), 'AE38': T2038(), 'AL41': T2041()}
