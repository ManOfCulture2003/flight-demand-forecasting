import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from matplotlib.figure import Figure
import flight_demand_forecasting as app


class SafeExportTests(unittest.TestCase):
    def test_partial_writes_preserve_each_previous_target(self):
        for name in ('backtest.csv', 'forecast.csv', 'backtest_metrics.json', 'flight_demand_forecast.png'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                target = root / name
                target.write_bytes(b'previous complete output')
                csv_write, text_write, savefig = pd.DataFrame.to_csv, Path.write_text, Figure.savefig
                calls = 0
                def broken_csv(frame, path, *args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if (name == 'backtest.csv' and calls == 1) or (name == 'forecast.csv' and calls == 2):
                        Path(path).write_bytes(b'partial')
                        raise OSError('interrupted export')
                    return csv_write(frame, path, *args, **kwargs)
                def broken_text(path, text, *args, **kwargs):
                    if name.endswith('.json'):
                        path.write_bytes(b'partial')
                        raise OSError('interrupted export')
                    return text_write(path, text, *args, **kwargs)
                def broken_chart(fig, path, *args, **kwargs):
                    if name.endswith('.png'):
                        Path(path).write_bytes(b'partial')
                        raise OSError('interrupted export')
                    return savefig(fig, path, *args, **kwargs)
                with patch.object(pd.DataFrame,'to_csv',broken_csv), patch.object(Path,'write_text',broken_text), patch.object(Figure,'savefig',broken_chart), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(OSError, 'interrupted'):
                        app.main(['--output', str(root)])
                self.assertEqual(target.read_bytes(), b'previous complete output')
                self.assertFalse(list(root.glob('.forecast-*')))
                self.assertFalse(app.plt.get_fignums())
