from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CommandErrors(unittest.TestCase):
    def test_output_conflicts_are_explained_without_overwriting_files(self):
        script = Path(__file__).with_name('flight_demand_forecasting.py').resolve()
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'forecast.csv'
            target.write_bytes(b'keep this file')
            for args, expected in ((['--output', str(target)], 'forecast.csv'),
                                   (['--input', str(target), '--output', folder], 'overwrite')):
                with self.subTest(args=args):
                    result = subprocess.run([sys.executable, str(script), *args],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn('Forecast failed', result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertNotIn('Traceback', result.stderr)
                    self.assertEqual(target.read_bytes(), b'keep this file')
                    self.assertEqual(list(Path(folder).iterdir()), [target])
