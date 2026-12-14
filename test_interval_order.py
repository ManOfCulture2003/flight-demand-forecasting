import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import flight_demand_forecasting as app


class IntervalOrderTests(unittest.TestCase):
    def fitted(self, lower, upper):
        fitted = Mock()
        fitted.forecast.return_value = pd.Series([200.] * 12)
        prediction = fitted.get_forecast.return_value
        prediction.predicted_mean = pd.Series([200.] * 6, index=pd.date_range('2025-01-01', periods=6, freq='MS'))
        prediction.conf_int.return_value = pd.DataFrame({'lower': [lower] * 6, 'upper': [upper] * 6})
        return fitted

    def test_finite_but_invalid_intervals_do_not_replace_existing_exports(self):
        for lower, upper in [(300, 100), (201, 300), (100, 199)]:
            with self.subTest(lower=lower, upper=upper), tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                saved = output / 'forecast.csv'
                saved.write_bytes(b'previous forecast')
                with patch.object(app, 'ARIMA') as arima, contextlib.redirect_stderr(io.StringIO()) as errors:
                    arima.return_value.fit.return_value = self.fitted(lower, upper)
                    with self.assertRaises(SystemExit) as raised:
                        app.main(['--output', str(output)])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('contain the point forecast', errors.getvalue())
                self.assertEqual(saved.read_bytes(), b'previous forecast')
                self.assertEqual(list(output.iterdir()), [saved])

    def test_zero_width_interval_at_prediction_is_valid(self):
        with patch.object(app, 'ARIMA') as arima:
            arima.return_value.fit.return_value = self.fitted(200, 200)
            _, _, bounds = app.forecast_and_validate(app.generate_data(), include_intervals=True)
        self.assertTrue((bounds.lower_95 == bounds.upper_95).all())
