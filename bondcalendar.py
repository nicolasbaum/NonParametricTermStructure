import numpy as np
import pandas as pd
from collections import defaultdict
import datetime
import functools

BOND_TICKERS = [
                'AO20',
                'AA21',
                'A2E2',
                'AY24',
                'AA25',
                'AA26',
                'A2E7',
                'DICA',
                'AA37',
                'PARA',
                'AA46',  
            ]

@functools.total_ordering
class Calendar(object):
    def __init__(self, df, bondName):
        self.bondName = bondName
        self.dates = self._tranformDates( df['Date'].values )
        self.payments = df['Total'].values
        self.paymentsDict = {d:p for d,p in zip(self.dates, self.payments)}

    @property
    def _maturity(self):
        return max(self.dates)

    def __lt__(self, other):
        return self._maturity < other._maturity

    def __eq__(self, other):
        return self._maturity == other._maturity

    def _tranformDates(self, Dates):
        result = []
        for date in Dates:
            if isinstance( date, str ):
                day,month,year = [ int(component) for component in date.split('/') ]
                if year<100:
                    year+=2000
                result.append( np.datetime64(datetime.date(year=year, month=month, day=day), 'D') )
            else:
                result.append( date.astype('datetime64[D]') )
        return result

class ListOfCalendars(object):
    def __init__(self, calendars):
        self.calendars = calendars
        self.payments = defaultdict(tuple)
        self._populatePayments()

    def _populatePayments(self):
        for calendar in self.calendars:
            for date in calendar.dates:
                self.payments[date]+=calendar.paymentsDict[date]

    def getPaymentMatrix(self, calcDate, daysInYear=365.25):
        """
        Returns (tSpan, pmtMatrix), bonds sorted by maturity. tSpan is in years, starts at calcDate (t=0)
        and holds every exact payment date, plus month starts to keep the quadrature fine.
        """
        calcDate = np.datetime64(calcDate, 'D')
        payments = [{d:p for d,p in calendar.paymentsDict.items() if d>=calcDate} for calendar in sorted(self.calendars)]
        paymentDates = {d for bond in payments for d in bond}
        month = np.timedelta64(1, 'M')
        monthStarts = np.arange(calcDate.astype('datetime64[M]')+month, max(paymentDates).astype('datetime64[M]')+month).astype('datetime64[D]')
        dates = np.array(sorted({calcDate} | paymentDates | set(monthStarts)))
        pmtMatrix = np.array([[bond.get(d, 0) for d in dates] for bond in payments], dtype=float)
        return (dates-calcDate).astype(int)/daysInYear, pmtMatrix

class BondCalendarLoader(object):
    def __init__(self, xlsPath):
        self.xlsPath = xlsPath
        self.calendarDFs = pd.read_excel(self.xlsPath, sheet_name=None)
        self.cl = None

    def getCalendarList(self):
        if not self.cl:
            self.calendarDict = { k:self.calendarDFs[k] for k in BOND_TICKERS }
            self.cl = ListOfCalendars( [ Calendar(self.calendarDFs[bondName], bondName) for bondName in BOND_TICKERS ] )
        return self.cl

    def getBondPrices(self):
        pricesDF = self.calendarDFs.get('Prices').loc[:,['Bond','Price']]
        pricesDF = pricesDF.set_index('Bond')
        pricesDF = pricesDF.reindex(BOND_TICKERS)
        tickersOrderedByMaturity = [ cal.bondName for cal in sorted(self.cl.calendars) ]
        return pricesDF.loc[tickersOrderedByMaturity]
