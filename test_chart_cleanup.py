import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from matplotlib.figure import Figure
import flight_demand_forecasting as forecast


class ChartCleanupTests(unittest.TestCase):
    def test_failed_chart_steps_close_only_the_report_figure(self):
        dates = pd.date_range('2025-01-01', periods=1, freq='MS')
        future = pd.Series([200.0], index=dates)
        bounds = pd.DataFrame({'lower_95': [180.0], 'upper_95': [220.0]}, index=dates)
        for method in ('tight_layout', 'savefig'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                unrelated = forecast.plt.figure()
                try:
                    with patch.object(forecast, 'forecast_and_validate', return_value=(future, {'holdout_predictions': []}, bounds)), patch.object(Figure, method, side_effect=OSError('chart unavailable')), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(OSError, 'chart unavailable'):
                            forecast.main(['--output', str(Path(folder)), '--horizon', '1'])
                    self.assertEqual(forecast.plt.get_fignums(), [unrelated.number])
                finally:
                    forecast.plt.close('all')
