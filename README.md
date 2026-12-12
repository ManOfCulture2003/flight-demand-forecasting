# Flight Demand Forecasting

**Educational portfolio project — default data is synthetic, not real employer, airline, or machinery data.**

Fits ARIMA to monthly demand; checks held-out 12-month error against a seasonal-naive baseline before generating future forecasts.

## Setup (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python flight_demand_forecasting.py
python -m unittest discover -v
```

The program writes generated artifacts under `outputs/` (ignored by Git). To analyze a local CSV instead, pass `--input your_file.csv`.

CSV fields: `Date,Passengers (consecutive months)`. Read the input validation code before substituting your data. No company or customer information should be uploaded without permission.

Header checks and parsing now use the same bounded UTF-8 snapshot (BOM supported). Duplicate headers, malformed quoting, and extra or missing cells are rejected before fitting. Blank lines and quoted commas are supported. The CSV parser also enforces its field-size safety limit. This prevents the file being changed between a separate validation read and the actual import.

Input must be a plain, uncompressed CSV of at most 5 MiB. The program checks this limit before parsing or fitting a model. Extract compressed files yourself and check their size first. This keeps accidental large imports from using unbounded input memory; it is not a guarantee about model runtime.

## Technical approach

`outputs/backtest.csv` records each of the 12 held-out months, its actual demand, the ARIMA prediction, and the seasonal-naive prediction. Use these rows to inspect errors behind the aggregate MAE scores. These are holdout predictions, separate from the future values in `forecast.csv`.

Fits ARIMA to monthly demand; checks held-out 12-month error against a seasonal-naive baseline before generating future forecasts.

The automated tests cover reproducibility and core validation/metrics. GitHub Actions runs the tests on pushes and pull requests.

## Limits

The metrics JSON includes seasonal mean absolute scaled error (MASE) for ARIMA and the seasonal-naive forecast. Each holdout MAE is divided by the mean absolute difference between training observations 12 months apart. The denominator uses training data only, and `mase_scale` records its unrounded value. Unlike MAE, MASE has no passenger-count units. A value below 1 means lower error than that in-training seasonal reference; it does not by itself mean ARIMA beat the held-out baseline. Use `model_beats_baseline` for that comparison. If the training scale is zero, both MASE values are JSON `null` and `mase_status` explains why. See the [forecasting textbook's scaled-error definition](https://otexts.com/fpp3/accuracy.html#scaled-errors).

The generated figures and model scores demonstrate code behavior **only**. They are not real-world business improvements, production deployments, or evidence of predictive accuracy on actual organizations. More real-world validation, data quality checks, and monitoring are needed before deployment.

## Forecast uncertainty (new)

`outputs/forecast.csv` now includes `predicted_passengers`, `lower_95`, and `upper_95` for each future month. The chart shades the same 95% ARIMA model interval. These are **model-based intervals**, not guarantees: they rely on ARIMA assumptions and do not account for sudden schedule, policy, economic or route changes. Bounds may fall below zero because the fitted model is unconstrained; do not interpret negative demand as physically possible. The intervals are for future forecasts, not for the 12-month held-out backtest.

Run `python -m unittest discover -s tests -v` to check the interval shape, dates, and CSV/chart outputs.

Chart rendering closes its own figure even if layout or saving fails, while leaving unrelated figures open. Output errors still propagate, and exports written before a chart error can remain on disk; this is not an all-or-nothing export.

The Python validation function accepts numeric text and returns numeric values without changing the caller’s Series. Invalid text, missing values, booleans, complex values, and non-finite counts are rejected before model fitting. CSV imports continue to use the same validation rules.

Forecast reports include separate optimizer convergence flags for the holdout and full-history fits (true, false, or null when unavailable). These flags do not measure accuracy. Non-finite predictions or evaluation errors stop export with a CLI error. The combined test runs real fits from CSV, injects a non-convergence flag to check serialization, reconciles exported errors, then injects an invalid future prediction and checks that existing output and source files survive. Earlier valid output can remain after a failed run; no fresh forecast is claimed.

Forecast intervals must contain the point prediction as well as being finite. Reversed bounds and intervals entirely above or below the prediction stop the CLI before replacing existing exports. A zero-width interval at the prediction remains valid. This is an output consistency check, not a guarantee of interval coverage on future observations.

Direct Python input rejects date and duration values as passenger counts before numeric conversion or model fitting. This avoids interpreting temporal values as numeric storage units. Tests cover both native temporal Series and object-backed Series while preserving the caller input.

Model outputs must contain exactly one holdout prediction per test month, exactly the requested number of future predictions, and one pair of interval bounds per future month. Unexpected shapes raise validation errors before exports start. This prevents silently shortened forecasts or accidental broadcasting of a single prediction.

Each backtest CSV, forecast CSV, metrics JSON and PNG chart is written to a temporary file beside the destination, then replaced after successful writing. Interrupted writes preserve the previous target and remove temporary files. This protects individual files, not the entire report folder as a transaction; files completed earlier may already contain new results.

Export recovery tests simulate a locked destination for both CSV files, the metrics JSON and the chart. They check that the previous target survives, temporary files and figures are cleaned up, and rerunning the forecast succeeds once the lock is released. Replacement failures still raise an operating-system error; the report folder is not updated as one transaction.

Saved metrics include run_configuration (horizon, history and holdout-training lengths, ARIMA order, interval confidence and synthetic seed) and software_versions for Python, NumPy, pandas, SciPy and statsmodels. The synthetic seed is null for CSV input because that seed does not generate imported data. Reproducing a CSV run still requires the same input file; private input paths are not recorded.

CSV dates must use YYYY-MM-DD month starts, such as 2026-01-01. Slash-separated dates, compact numeric dates and timestamps are rejected before model fitting or file creation, instead of relying on locale-sensitive date inference. Existing checks still reject invalid calendar dates, missing months and duplicate months.

forecast.csv now includes seasonal_naive_prediction alongside the ARIMA forecast, and the chart shows both. The baseline repeats the last 12 observed months in order, including a second repetition for horizons above 12 months. Tests check the exported values and month labels for horizons of 1, 12 and 24 months. This is a simple comparison forecast, not a guarantee about future demand; the shaded interval still belongs only to ARIMA.
