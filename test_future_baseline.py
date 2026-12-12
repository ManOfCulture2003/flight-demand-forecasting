import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import flight_demand_forecasting as app


class FutureBaselineTests(unittest.TestCase):
    def test_exports_repeat_last_observed_year_for_each_future_month(self):
        for horizon in (1, 12, 24):
            with self.subTest(horizon=horizon), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                history = app.generate_data(months=36)
                history.iloc[-12:] = np.arange(100, 112)
                source = root/'input.csv'
                history.rename('Passengers').to_csv(source, index_label='Date')
                with contextlib.redirect_stdout(io.StringIO()):
                    app.main(['--input', str(source), '--horizon', str(horizon), '--output', str(root/'out')])
                forecast = pd.read_csv(root/'out'/'forecast.csv')
                np.testing.assert_array_equal(forecast['seasonal_naive_prediction'], np.resize(np.arange(100,112), horizon))
                expected = pd.date_range(history.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq='MS')
                self.assertEqual(forecast['Date'].tolist(), expected.strftime('%Y-%m-%d').tolist())
