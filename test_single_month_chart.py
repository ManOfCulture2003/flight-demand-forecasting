import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from matplotlib.figure import Figure
import flight_demand_forecasting as app


class SingleMonthChartTests(unittest.TestCase):
    def test_points_and_interval_match_export_inside_plot(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(Figure, 'savefig', autospec=True) as save, contextlib.redirect_stdout(io.StringIO()):
                app.main(['--output', folder, '--horizon', '1'])
            row = pd.read_csv(Path(folder) / 'forecast.csv').iloc[0]
            ax = save.call_args.args[0].axes[0]
            _, model, baseline = ax.lines
            month = model.get_xdata(orig=False)[0]
            self.assertLess(month, ax.get_xlim()[1])
            for line, key in [(model, 'predicted_passengers'), (baseline, 'seasonal_naive_prediction')]:
                self.assertNotIn(line.get_marker(), (None, 'None', ''))
                self.assertEqual(line.get_xdata(orig=False)[0], month)
                self.assertAlmostEqual(line.get_ydata()[0], row[key])
            segment = ax.collections[0].get_segments()[0]
            for point, key in zip(segment, ['lower_95', 'upper_95']):
                self.assertEqual(point[0], month)
                self.assertAlmostEqual(point[1], row[key])
