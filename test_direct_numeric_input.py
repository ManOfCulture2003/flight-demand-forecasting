import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from flight_demand_forecasting import generate_data, validate, forecast_and_validate


class DirectNumericInputTests(unittest.TestCase):
    def test_numeric_text_is_normalized_without_changing_the_caller(self):
        numeric = generate_data()
        text = numeric.astype(str)
        original = text.copy()
        actual = validate(text)
        np.testing.assert_allclose(actual.to_numpy(), numeric.to_numpy())
        pd.testing.assert_series_equal(text, original)

    def test_invalid_numeric_values_fail_before_model_fit(self):
        for value in ('not a count', '', None, complex(2, 1), float('inf'), True):
            with self.subTest(value=value):
                series = generate_data().astype(object)
                series.iloc[0] = value
                with patch('flight_demand_forecasting.ARIMA') as arima:
                    with self.assertRaises(ValueError):
                        forecast_and_validate(series)
                    arima.assert_not_called()
