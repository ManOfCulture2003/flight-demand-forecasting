import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import flight_demand_forecasting as app


class NullByteTests(unittest.TestCase):
    def test_null_bytes_rejected_before_fitting_or_export(self):
        clean = app.generate_data().rename('Passengers').to_csv(index_label='Date')
        for text in (clean.replace('Passengers', 'Passengers\x00extra'),
                     clean.replace('2020-01-01', '2020-01-01\x00extra'),
                     clean.replace(clean.splitlines()[1], clean.splitlines()[1] + '\x00extra')):
            with self.subTest(text=text[:60]), tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / 'source.csv'
                source.write_bytes(text.encode())
                output = Path(folder) / 'out'
                with patch.object(app, 'ARIMA') as arima, contextlib.redirect_stderr(io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as raised:
                        app.main(['--input', str(source), '--output', str(output)])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('null byte', error.getvalue())
                arima.assert_not_called()
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
