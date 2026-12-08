import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import flight_demand_forecasting as app


class LockedExportTests(unittest.TestCase):
    def test_locked_destination_preserves_output_and_allows_retry(self):
        for name in ('backtest.csv', 'forecast.csv', 'backtest_metrics.json', 'flight_demand_forecast.png'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                target = root / name
                target.write_bytes(b'previous complete output')
                replace = app.os.replace

                def locked_replace(source, destination):
                    if Path(destination) == target:
                        raise PermissionError('destination is locked')
                    return replace(source, destination)

                with patch.object(app.os, 'replace', locked_replace), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(PermissionError, 'locked'):
                        app.main(['--output', str(root)])
                self.assertEqual(target.read_bytes(), b'previous complete output')
                self.assertFalse(list(root.glob('.forecast-*')))
                self.assertFalse(app.plt.get_fignums())
                with contextlib.redirect_stdout(io.StringIO()):
                    app.main(['--output', str(root)])
                self.assertNotEqual(target.read_bytes(), b'previous complete output')
                self.assertGreater(target.stat().st_size, 0)
                self.assertFalse(list(root.glob('.forecast-*')))
                self.assertFalse(app.plt.get_fignums())
