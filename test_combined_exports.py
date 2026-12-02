import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import flight_demand_forecasting as app


class CombinedExportTests(unittest.TestCase):
    def test_csv_exports_keep_fit_status_and_survive_invalid_replacement(self):
        real_arima = app.ARIMA
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / 'source.csv', root / 'out'
            app.generate_data().rename('Passengers').to_csv(source, index_label='Date')
            original = source.read_bytes()

            def controlled_fit(series, **kwargs):
                fitted = real_arima(series, **kwargs).fit()
                # Exercise JSON conversion of a reported non-convergence flag.
                fitted.mle_retvals = {**fitted.mle_retvals, 'converged': np.bool_(False)}
                return Mock(fit=Mock(return_value=fitted))

            args = ['--input', str(source), '--output', str(output), '--horizon', '3']
            with patch.object(app, 'ARIMA', side_effect=controlled_fit), contextlib.redirect_stdout(io.StringIO()):
                app.main(args)
            report = json.loads((output / 'backtest_metrics.json').read_text())
            self.assertEqual(report['fit_convergence'], {'holdout': False, 'full_history': False})
            self.assertEqual(report['data_source'], 'user-supplied CSV')
            backtest = pd.read_csv(output / 'backtest.csv')
            mae = np.abs(backtest.actual_passengers - backtest.arima_prediction).mean()
            self.assertAlmostEqual(report['arima_mae'], mae, places=3)
            self.assertEqual(report['arima_mase'], round(mae / report['mase_scale'], 4))
            self.assertEqual(len(pd.read_csv(output / 'forecast.csv')), 3)
            saved = {p.name: p.read_bytes() for p in output.iterdir()}

            def invalid_full_fit(series, **kwargs):
                fitted = real_arima(series, **kwargs).fit()
                if len(series) == 60:
                    fitted.get_forecast = Mock(return_value=Mock(predicted_mean=pd.Series([np.nan] * 3)))
                return Mock(fit=Mock(return_value=fitted))

            errors = io.StringIO()
            with patch.object(app, 'ARIMA', side_effect=invalid_full_fit), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit) as raised:
                    app.main(args)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('non-finite future', errors.getvalue())
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, saved)
            self.assertEqual(source.read_bytes(), original)
