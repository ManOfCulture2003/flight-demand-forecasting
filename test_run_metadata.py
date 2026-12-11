import contextlib
import io
import json
from importlib.metadata import version
from pathlib import Path
import platform
import tempfile
import unittest

import flight_demand_forecasting as app


class RunMetadataTests(unittest.TestCase):
    def test_saved_reports_record_settings_for_synthetic_and_csv_input(self):
        for use_csv in (False, True):
            with self.subTest(use_csv=use_csv), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                arguments = ['--seed', '7', '--horizon', '3', '--output', str(root / 'report')]
                if use_csv:
                    source = root / 'input.csv'
                    app.generate_data(seed=7, months=36).rename('Passengers').to_csv(source, index_label='Date')
                    arguments += ['--input', str(source)]
                with contextlib.redirect_stdout(io.StringIO()):
                    app.main(arguments)
                report = json.loads((root / 'report' / 'backtest_metrics.json').read_text())
                self.assertEqual(report['run_configuration'], {
                    'synthetic_seed': None if use_csv else 7,
                    'horizon_months': 3, 'history_months': 36 if use_csv else 60,
                    'training_months': 24 if use_csv else 48,
                    'arima_order': [1, 1, 1], 'interval_confidence': 0.95})
                self.assertEqual(report['software_versions'], {
                    'python': platform.python_version(),
                    **{name: version(name) for name in ('numpy', 'pandas', 'scipy', 'statsmodels')}})
