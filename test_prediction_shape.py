import unittest
from unittest.mock import Mock, patch
import pandas as pd
import flight_demand_forecasting as app


class PredictionShapeTests(unittest.TestCase):
    def test_wrong_length_predictions_and_bounds_are_rejected(self):
        for stage in ('holdout','future','bounds'):
            with self.subTest(stage=stage):
                fit = Mock()
                fit.forecast.return_value = pd.Series([200.] * (1 if stage == 'holdout' else 12))
                prediction = fit.get_forecast.return_value
                prediction.predicted_mean = pd.Series([200.] * (1 if stage == 'future' else 6))
                prediction.conf_int.return_value = pd.DataFrame([[100.,300.]] * (1 if stage == 'bounds' else 6))
                with patch.object(app, 'ARIMA') as arima:
                    arima.return_value.fit.return_value = fit
                    with self.assertRaisesRegex(ValueError, 'shape'):
                        app.forecast_and_validate(app.generate_data(), horizon=6)
