import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import flight_demand_forecasting as app


class BooleanDemandTests(unittest.TestCase):
    def test_boolean_series_rejected_before_model_fit(self):
        series = app.generate_data().astype(bool)
        with patch.object(app, 'ARIMA') as arima:
            with self.assertRaisesRegex(ValueError, 'boolean'):
                app.forecast_and_validate(series)
        arima.assert_not_called()

    def test_boolean_csv_is_a_clear_cli_error(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'input.csv'
            app.generate_data().astype(bool).rename('Passengers').to_csv(source, index_label='Date')
            with patch.object(app, 'ARIMA') as arima, contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    app.main(['--input', str(source), '--output', str(Path(folder) / 'out')])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('boolean', error.getvalue())
            arima.assert_not_called()
            self.assertFalse((Path(folder) / 'out').exists())
