"""Reproducible monthly ARIMA forecasting with holdout and seasonal-naive baseline."""
import argparse
from datetime import date, timedelta
import csv
from io import StringIO
import json
import os
import re
import platform
from importlib.metadata import version
from tempfile import NamedTemporaryFile
from pathlib import Path
from numbers import Integral
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

def read_csv_snapshot(path):
    """Validate and parse the same bounded UTF-8 CSV snapshot."""
    maximum = 5 * 1024 * 1024
    with path.open("rb") as source:
        payload = source.read(maximum + 1)
    if len(payload) > maximum:
        raise ValueError(f"Input CSV exceeds the {maximum // (1024 * 1024)} MiB file-size limit")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Input must be a plain UTF-8 CSV; extract compressed files first") from exc
    if "\x00" in text:
        raise ValueError("Input CSV contains a null byte; remove binary or corrupted content before importing")
    header = None
    try:
        for row in csv.reader(StringIO(text), strict=True):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if header is None:
                header = row
                if len(header) != len(set(header)):
                    raise ValueError("CSV contains duplicate column names")
            elif len(row) != len(header):
                raise ValueError("CSV row width does not match the header")
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc
    if header is None:
        raise ValueError("Input CSV contains no header")
    return pd.read_csv(StringIO(text), keep_default_na=False)


def generate_data(seed=42, months=60):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=months, freq="MS")
    t = np.arange(months)
    values = 180 + 1.7*t + 22*np.sin(2*np.pi*t/12) + rng.normal(0, 5, months)
    return pd.Series(values, index=dates, name="passengers", dtype=float)

def validate(series):
    if series.map(lambda value: isinstance(value, (date, timedelta, np.datetime64, np.timedelta64))).any():
        raise ValueError("Passenger counts cannot contain date or time values")
    if series.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Passenger counts must be numeric, not boolean values")
    if series.map(lambda value: isinstance(value, (complex, np.complexfloating))).any():
        raise ValueError("Passenger counts must be real numbers")
    try:
        series = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Passenger counts must be numeric") from exc
    if len(series) < 30 or series.isna().any() or (series < 0).any():
        raise ValueError("At least 30 valid, nonnegative monthly observations required")
    if not np.isfinite(series).all():
        raise ValueError("Passenger counts must be finite")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Date index required")
    series = series.sort_index()
    if not series.index.equals(pd.date_range(series.index.min(), periods=len(series), freq="MS")):
        raise ValueError("Dates must be consecutive unique month starts")
    return series

def fit_converged(fitted):
    """Return a JSON-safe optimizer status, or None when it is not reported."""
    metadata = getattr(fitted, "mle_retvals", None)
    value = metadata.get("converged") if isinstance(metadata, dict) else None
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def forecast_and_validate(series, horizon=6, include_intervals=False):
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or not 1 <= horizon <= 24:
        raise ValueError("horizon must be an integer between 1 and 24")
    series = validate(series)
    train, test = series.iloc[:-12], series.iloc[-12:]
    holdout_fit = ARIMA(train, order=(1,1,1)).fit()
    backtest = holdout_fit.forecast(steps=12)
    if backtest.shape != (len(test),):
        raise ValueError("Model returned an unexpected holdout prediction shape")
    if not np.isfinite(backtest.to_numpy()).all():
        raise ValueError("Model returned non-finite holdout predictions")
    baseline = train.iloc[-12:].to_numpy()
    model_mae = float(np.mean(np.abs(test.to_numpy()-backtest.to_numpy())))
    baseline_mae = float(np.mean(np.abs(test.to_numpy()-baseline)))
    if not np.isfinite([model_mae, baseline_mae]).all():
        raise ValueError("Evaluation returned non-finite errors; check the scale of the input data")
    # Seasonal MASE uses training data only for its scale (monthly period = 12).
    train_values = train.to_numpy()
    mase_scale = float(np.mean(np.abs(train_values[12:] - train_values[:-12])))
    if not np.isfinite(mase_scale):
        raise ValueError("Training seasonal error scale must be finite")
    scaled_errors = [model_mae / mase_scale, baseline_mae / mase_scale] if mase_scale > 0 else [None, None]
    if mase_scale > 0 and not np.isfinite(scaled_errors).all():
        raise ValueError("Scaled forecast errors must be finite")
    holdout_predictions = pd.DataFrame({
        "Date": test.index.strftime("%Y-%m-%d"),
        "actual_passengers": test.to_numpy(),
        "arima_prediction": backtest.to_numpy(),
        "seasonal_naive_prediction": baseline,
    }).to_dict(orient="records")
    full_fit = ARIMA(series, order=(1,1,1)).fit()
    prediction = full_fit.get_forecast(steps=horizon)
    future = prediction.predicted_mean
    if future.shape != (horizon,):
        raise ValueError("Model returned an unexpected future prediction shape")
    if not np.isfinite(future.to_numpy()).all():
        raise ValueError("Model returned non-finite future predictions")
    bounds = prediction.conf_int(alpha=0.05)
    if bounds.shape != (horizon, 2):
        raise ValueError("Model returned an unexpected interval shape")
    intervals = pd.DataFrame({"lower_95": bounds.iloc[:, 0].to_numpy(),
                              "upper_95": bounds.iloc[:, 1].to_numpy()}, index=future.index)
    if not np.isfinite(intervals.to_numpy()).all():
        raise ValueError("Model returned non-finite forecast intervals")
    if ((intervals["lower_95"].to_numpy() > future.to_numpy()).any()
            or (future.to_numpy() > intervals["upper_95"].to_numpy()).any()):
        raise ValueError("Forecast intervals must contain the point forecast")
    metrics = {"holdout_months":12, "arima_mae":round(model_mae,3),
                    "fit_convergence":{"holdout":fit_converged(holdout_fit),
                                       "full_history":fit_converged(full_fit)},
                    "mase_scale":mase_scale,
                    "mase_seasonal_period":12,
                    "mase_status":"available" if mase_scale > 0 else "undefined_zero_training_scale",
                    "arima_mase":round(scaled_errors[0], 4) if mase_scale > 0 else None,
                    "seasonal_naive_mase":round(scaled_errors[1], 4) if mase_scale > 0 else None,
                    "seasonal_naive_mae":round(baseline_mae,3),
                    "model_beats_baseline":model_mae < baseline_mae,
                    "holdout_predictions":holdout_predictions}
    if include_intervals:
        return future, metrics, intervals
    return future, metrics

def save_output(path, writer):
    """Replace an individual export only after its writer finishes."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".forecast-", suffix=path.suffix, delete=False) as handle:
            temporary = Path(handle.name)
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional monthly CSV: Date,Passengers")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 1 <= args.horizon <= 24:
        parser.error("--horizon must be between 1 and 24")
    if args.input:
        source = args.input.resolve()
        destinations = [args.output / name for name in (
            "forecast.csv", "backtest.csv", "backtest_metrics.json", "flight_demand_forecast.png")]
        if any(path.resolve() == source or (path.exists() and path.samefile(args.input))
               for path in destinations):
            raise ValueError("Export would overwrite the input file; choose a different output directory")
    try:
        if args.input:
            df = read_csv_snapshot(args.input)
            if not {"Date","Passengers"}.issubset(df.columns):
                parser.error("CSV needs Date and Passengers")
            if not df['Date'].map(lambda value: isinstance(value, str) and bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}', value))).all():
                raise ValueError("CSV dates must use YYYY-MM-DD month starts, for example 2026-01-01")
            series = pd.Series(pd.to_numeric(df["Passengers"]).to_numpy(),
                index=pd.to_datetime(df["Date"], format='%Y-%m-%d', errors='raise'), name="passengers")
        else:
            series = generate_data(args.seed)
        series = validate(series)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        future, metrics, intervals = forecast_and_validate(series, args.horizon, include_intervals=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    data_source = "user-supplied CSV" if args.input else "synthetic"
    metrics["data_source"] = data_source
    metrics["run_configuration"] = {
        "synthetic_seed": args.seed if args.input is None else None,
        "horizon_months": args.horizon,
        "history_months": len(series),
        "training_months": len(series) - 12,
        "arima_order": [1, 1, 1],
        "interval_confidence": 0.95,
    }
    metrics["software_versions"] = {
        "python": platform.python_version(),
        **{name: version(name) for name in ('numpy', 'pandas', 'scipy', 'statsmodels')},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    backtest_table = pd.DataFrame(metrics.pop("holdout_predictions"))
    save_output(args.output/"backtest.csv", lambda path: backtest_table.to_csv(path, index=False))
    forecast_table = pd.DataFrame({"predicted_passengers": future.to_numpy(),
                                   "seasonal_naive_prediction": np.resize(series.iloc[-12:].to_numpy(), args.horizon),
                                   "lower_95": intervals["lower_95"].to_numpy(),
                                   "upper_95": intervals["upper_95"].to_numpy()}, index=future.index)
    save_output(args.output/"forecast.csv", lambda path: forecast_table.to_csv(path, index_label="Date"))
    save_output(args.output/"backtest_metrics.json", lambda path: path.write_text(json.dumps(metrics, indent=2)+"\n",encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(9, 4))
    try:
        series.plot(ax=ax, label="History")
        single = len(future) == 1
        future.plot(ax=ax, label="ARIMA", style="o" if single else "--")
        pd.Series(forecast_table['seasonal_naive_prediction'].to_numpy(), index=future.index).plot(
            ax=ax, label="Seasonal naive", style='x' if single else ':')
        if single:
            month = ax.lines[1].get_xdata(orig=False)[0]
            ax.set_xlim(right=month + 1)
            ax.vlines(month, intervals["lower_95"], intervals["upper_95"],
                      color='tab:orange', label="95% model interval", zorder=1)
        else:
            ax.fill_between(future.index, intervals["lower_95"], intervals["upper_95"],
                            alpha=0.2, label="95% model interval")
        ax.set(title=f"Monthly demand ({data_source})", ylabel="Demand")
        ax.legend()
        fig.tight_layout()
        save_output(args.output/"flight_demand_forecast.png", lambda path: fig.savefig(path, dpi=160))
    finally:
        plt.close(fig)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Forecast failed: {exc}") from None
