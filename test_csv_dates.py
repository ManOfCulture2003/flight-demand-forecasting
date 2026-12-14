import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import flight_demand_forecasting as app


class CsvDateTests(unittest.TestCase):
    def test_ambiguous_or_non_iso_dates_stop_before_fitting_and_exports(self):
        for date_format in ('%m/%d/%Y', '%Y/%m/%d', '%Y%m%d', '%Y-%m-%dT00:00:00'):
            with self.subTest(date_format=date_format), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                series = app.generate_data(months=36)
                series.index = series.index.strftime(date_format)
                source = root / 'input.csv'
                series.rename('Passengers').to_csv(source, index_label='Date')
                output = root / 'report'
                with patch.object(app, 'forecast_and_validate') as fit, contextlib.redirect_stderr(io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as raised:
                        app.main(['--input', str(source), '--output', str(output)])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('YYYY-MM-DD', error.getvalue())
                fit.assert_not_called()
                self.assertFalse(output.exists())
