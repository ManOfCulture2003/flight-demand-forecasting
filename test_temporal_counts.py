import unittest
from unittest.mock import patch
import pandas as pd
import flight_demand_forecasting as app


class TemporalCountsTests(unittest.TestCase):
    def test_dates_and_durations_cannot_be_passenger_counts(self):
        index = app.generate_data().index
        for values in (pd.date_range('2020-01-01', periods=len(index)),
                       pd.timedelta_range('1 day', periods=len(index))):
            for dtype in (None, object):
                with self.subTest(kind=type(values).__name__, dtype=dtype):
                    series = pd.Series(values, index=index, dtype=dtype)
                    original = series.copy()
                    with patch.object(app, 'ARIMA') as arima:
                        with self.assertRaisesRegex(ValueError, 'date or time'):
                            app.forecast_and_validate(series)
                        arima.assert_not_called()
                    pd.testing.assert_series_equal(series, original)
