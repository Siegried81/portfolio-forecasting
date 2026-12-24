"""Unit tests for src/forecasting.py — priority on fallback branches."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.config import MIN_HISTORY_POINTS_FOR_FORECAST, MIN_HISTORY_POINTS_FOR_LSTM
from src.forecasting import (
    FORECAST_MODELS,
    IN_SAMPLE_BAND_MODELS,
    _get_gradient_boosted_regressor,
    arima_forecast,
    ets_forecast,
    forecast_all_assets,
    lstm_forecast,
    ml_regression_forecast,
    naive_forecast,
    theta_forecast,
)


def _price_series(n: int, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    returns = rng.normal(0.0005, 0.01, n)
    prices = 100 * np.cumprod(1 + returns)
    return pd.Series(prices, index=idx, name="PRICE")


# ---------------------------------------------------------------------------
# naive_forecast
# ---------------------------------------------------------------------------

def test_naive_forecast_shape_and_index():
    prices = _price_series(60)
    result = naive_forecast(prices, horizon=10)
    assert len(result["forecast"]) == 10
    assert (result["upper"] >= result["forecast"]).all()
    assert (result["lower"] <= result["forecast"]).all()
    assert result["forecast"].index[0] > prices.index[-1]


@pytest.mark.parametrize("frequency", ["weekly", "monthly", "yearly"])
def test_naive_forecast_uses_selected_frequency(frequency):
    prices = _price_series(260)
    result = naive_forecast(prices, horizon=3, frequency=frequency)

    assert len(result["forecast"]) == 3
    assert (result["forecast"].index > prices.index[-1]).all()
    assert result["forecast"].index.is_monotonic_increasing


# ---------------------------------------------------------------------------
# ets_forecast
# ---------------------------------------------------------------------------

def test_ets_forecast_falls_back_to_naive_on_short_history():
    short_prices = _price_series(MIN_HISTORY_POINTS_FOR_FORECAST - 5)
    result = ets_forecast(short_prices, horizon=10)
    expected = naive_forecast(short_prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_ets_forecast_runs_on_sufficient_history():
    prices = _price_series(120)
    result = ets_forecast(prices, horizon=15)
    assert len(result["forecast"]) == 15
    assert not result["forecast"].isna().any()


def test_ets_and_arima_forecast_do_not_raise_supported_index_futurewarning():
    prices = _price_series(120)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ets_forecast(prices, horizon=10)
        arima_forecast(prices, horizon=10, max_p=1, max_q=1)
    supported_index_warnings = [
        w for w in caught
        if issubclass(w.category, FutureWarning) and "supported index" in str(w.message)
    ]
    assert supported_index_warnings == []


# ---------------------------------------------------------------------------
# theta_forecast
# ---------------------------------------------------------------------------

def test_theta_forecast_falls_back_to_naive_on_short_history():
    short_prices = _price_series(MIN_HISTORY_POINTS_FOR_FORECAST - 5)
    result = theta_forecast(short_prices, horizon=10)
    expected = naive_forecast(short_prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_theta_forecast_runs_on_sufficient_history():
    prices = _price_series(120)
    result = theta_forecast(prices, horizon=15)
    assert len(result["forecast"]) == 15
    assert not result["forecast"].isna().any()
    assert (result["forecast"].index > prices.index[-1]).all()


def test_theta_forecast_confidence_band_widens_with_horizon():
    prices = _price_series(120, seed=2)
    result = theta_forecast(prices, horizon=20)
    band_width = (result["upper"] - result["lower"]).values
    assert band_width[-1] > band_width[0]
    assert (np.diff(band_width) >= -1e-9).all()


def test_theta_forecast_lower_upper_bracket_the_point_forecast():
    prices = _price_series(120, seed=3)
    result = theta_forecast(prices, horizon=10)
    assert (result["lower"] <= result["forecast"]).all()
    assert (result["forecast"] <= result["upper"]).all()


def test_theta_forecast_keeps_half_the_slope_of_a_pure_linear_trend():
    # Worked by hand: on a noiseless line SES puts alpha at 1, so the level is
    # the last price (100 + 0.5 * 149 = 174.5) and the drift term is b/2 * h.
    # Theta keeps HALF the slope (Hyndman & Billah, 2003), so 0.25 a step,
    # not the 0.5 of the line itself.
    idx = pd.bdate_range("2024-01-01", periods=150)
    trend_prices = pd.Series(100 + 0.5 * np.arange(150), index=idx)
    result = theta_forecast(trend_prices, horizon=10)
    expected = 174.5 + 0.25 * np.arange(1, 11)
    np.testing.assert_allclose(result["forecast"].values, expected, atol=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_theta_forecast_matches_statsmodels_theta_model(seed):
    # Same method, no seasonal step: the forecasts must be the same numbers.
    from statsmodels.tsa.forecasting.theta import ThetaModel

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=500)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0008, 0.015, 500)), index=idx)
    ours = theta_forecast(prices, horizon=20)["forecast"].to_numpy()
    reference = ThetaModel(prices.to_numpy(), deseasonalize=False).fit().forecast(20).to_numpy()
    np.testing.assert_allclose(ours, reference, rtol=1e-8)


def test_theta_forecast_falls_back_to_naive_when_ses_fails(monkeypatch):
    import src.forecasting as forecasting_module

    prices = _price_series(120, seed=4)

    def _broken_ses(*args, **kwargs):
        raise RuntimeError("simulated SES failure")

    monkeypatch.setattr(forecasting_module, "StateSpaceExpSmoothing", _broken_ses)
    result = theta_forecast(prices, horizon=10)
    expected = naive_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


# ---------------------------------------------------------------------------
# arima_forecast
# ---------------------------------------------------------------------------

def test_arima_forecast_falls_back_to_naive_on_short_history():
    short_prices = _price_series(MIN_HISTORY_POINTS_FOR_FORECAST - 5)
    result = arima_forecast(short_prices, horizon=10)
    expected = naive_forecast(short_prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_arima_forecast_falls_back_to_naive_when_no_order_converges():
    idx = pd.bdate_range("2024-01-01", periods=MIN_HISTORY_POINTS_FOR_FORECAST + 10)
    constant_prices = pd.Series([100.0] * len(idx), index=idx)
    result = arima_forecast(constant_prices, horizon=10, max_p=1, max_q=1)
    assert len(result["forecast"]) == 10
    assert not result["forecast"].isna().any()


# ---------------------------------------------------------------------------
# forecast_all_assets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_name", list(FORECAST_MODELS.keys()))
def test_forecast_all_assets_returns_one_column_per_ticker(model_name):
    prices = pd.DataFrame({
        "AAA": _price_series(80, seed=1).values,
        "BBB": _price_series(80, seed=2).values,
    }, index=_price_series(80, seed=1).index)
    forecast = forecast_all_assets(prices, horizon=10, model_name=model_name)
    assert list(forecast.columns) == ["AAA", "BBB"]
    assert len(forecast) == 10
    assert not forecast.isna().any().any()


# ---------------------------------------------------------------------------
# ml_regression_forecast
# ---------------------------------------------------------------------------

def test_ml_regression_forecast_falls_back_to_naive_on_short_history():
    short_prices = _price_series(MIN_HISTORY_POINTS_FOR_FORECAST - 5)
    result = ml_regression_forecast(short_prices, horizon=10)
    expected = naive_forecast(short_prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_ml_regression_forecast_falls_back_to_naive_with_too_few_windows_after_lookback():
    prices = _price_series(MIN_HISTORY_POINTS_FOR_FORECAST + 5)
    result = ml_regression_forecast(prices, horizon=10, lookback=MIN_HISTORY_POINTS_FOR_FORECAST - 10)
    expected = naive_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_ml_regression_forecast_runs_on_sufficient_history():
    prices = _price_series(150, seed=1)
    result = ml_regression_forecast(prices, horizon=15, model_type="gradient_boosting")
    assert len(result["forecast"]) == 15
    assert not result["forecast"].isna().any()
    assert (result["forecast"].index > prices.index[-1]).all()


def test_ml_regression_forecast_confidence_band_widens_with_horizon():
    prices = _price_series(150, seed=2)
    result = ml_regression_forecast(prices, horizon=20, model_type="gradient_boosting")
    band_width = (result["upper"] - result["lower"]).values
    assert band_width[-1] > band_width[0]
    assert (np.diff(band_width) >= -1e-9).all()


def test_ml_regression_forecast_lower_upper_bracket_the_point_forecast():
    prices = _price_series(150, seed=3)
    result = ml_regression_forecast(prices, horizon=10, model_type="gradient_boosting")
    assert (result["lower"] <= result["forecast"]).all()
    assert (result["forecast"] <= result["upper"]).all()


def test_ml_regression_forecast_random_forest_backend_runs_without_crashing():
    prices = _price_series(150, seed=4)
    result = ml_regression_forecast(prices, horizon=10, model_type="random_forest")
    assert len(result["forecast"]) == 10
    assert not result["forecast"].isna().any()


def test_ml_regression_forecast_auto_falls_back_to_gradient_boosting_without_xgboost(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name.split(".")[0] == "xgboost":
            raise ImportError("simulated: xgboost not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    prices = _price_series(150, seed=5)
    result = ml_regression_forecast(prices, horizon=10, model_type="auto")
    assert len(result["forecast"]) == 10
    assert not result["forecast"].isna().any()


@pytest.mark.parametrize("model_type", ["gradient_boosting", "random_forest", "xgboost", "auto"])
def test_get_gradient_boosted_regressor_pins_random_state_on_every_backend(model_type):
    # Every backend must fix its seed, or the "Forecast-based" portfolio's
    # weights are not reproducible between runs.
    if model_type in {"xgboost", "auto"}:
        pytest.importorskip("xgboost")
    model = _get_gradient_boosted_regressor(model_type, n_estimators=10)
    assert model.get_params()["random_state"] == 0


@pytest.mark.parametrize("model_type", ["xgboost", "auto"])
def test_get_gradient_boosted_regressor_pins_xgboost_to_one_thread(model_type):
    # n_jobs=1 so gradient summation order — and therefore the forecast — does
    # not depend on how many cores the host happens to have.
    pytest.importorskip("xgboost")
    model = _get_gradient_boosted_regressor(model_type, n_estimators=10)
    assert type(model).__name__ == "XGBRegressor"
    assert model.get_params()["n_jobs"] == 1


def test_ml_regression_forecast_is_deterministic_across_repeated_calls():
    # The default "auto" backend (XGBoost when installed) must give bit-identical
    # forecasts for identical input, the same guarantee lstm_forecast already has.
    prices = _price_series(150, seed=11)
    first = ml_regression_forecast(prices, horizon=10)
    second = ml_regression_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(first["forecast"], second["forecast"])
    pd.testing.assert_series_equal(first["lower"], second["lower"])
    pd.testing.assert_series_equal(first["upper"], second["upper"])


def test_in_sample_band_models_are_real_forecast_models():
    # The UI warns on exactly these names, so a typo here would silently stop
    # the warning from ever showing.
    assert IN_SAMPLE_BAND_MODELS <= set(FORECAST_MODELS)


def test_in_sample_band_models_lists_only_the_residual_scaled_models():
    assert IN_SAMPLE_BAND_MODELS == {
        "ML regression (gradient boosting)",
        "LSTM (recurrent neural net)",
    }


def test_ml_regression_forecast_falls_back_to_naive_when_fitting_raises(monkeypatch):
    import src.forecasting as forecasting_module

    prices = _price_series(150, seed=6)

    def _broken_regressor(*args, **kwargs):
        raise RuntimeError("simulated fit failure")

    monkeypatch.setattr(forecasting_module, "_get_gradient_boosted_regressor", _broken_regressor)
    result = ml_regression_forecast(prices, horizon=10)
    expected = naive_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


# ---------------------------------------------------------------------------
# lstm_forecast
# ---------------------------------------------------------------------------

def test_lstm_forecast_falls_back_to_naive_on_short_history():
    short_prices = _price_series(MIN_HISTORY_POINTS_FOR_LSTM - 10)
    result = lstm_forecast(short_prices, horizon=10)
    expected = naive_forecast(short_prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_lstm_forecast_runs_on_sufficient_history():
    prices = _price_series(150)
    result = lstm_forecast(prices, horizon=15, epochs=20)
    assert len(result["forecast"]) == 15
    assert not result["forecast"].isna().any()
    assert (result["forecast"].index > prices.index[-1]).all()


def test_lstm_forecast_confidence_band_widens_with_horizon():
    prices = _price_series(150, seed=3)
    result = lstm_forecast(prices, horizon=20, epochs=20)
    band_width = (result["upper"] - result["lower"]).values
    assert band_width[-1] > band_width[0]
    assert (np.diff(band_width) >= -1e-9).all()


def test_lstm_forecast_lower_upper_bracket_the_point_forecast():
    prices = _price_series(150, seed=4)
    result = lstm_forecast(prices, horizon=10, epochs=20)
    assert (result["lower"] <= result["forecast"]).all()
    assert (result["forecast"] <= result["upper"]).all()


def test_lstm_forecast_is_deterministic_given_the_same_input():
    prices = _price_series(150, seed=5)
    result_a = lstm_forecast(prices, horizon=10, epochs=15)
    result_b = lstm_forecast(prices, horizon=10, epochs=15)
    pd.testing.assert_series_equal(result_a["forecast"], result_b["forecast"])


def test_lstm_forecast_falls_back_to_naive_when_training_raises(monkeypatch):
    # OSError, not just ImportError: on Windows a policy-blocked torch DLL fails
    # at import with WinError, which pytest.importorskip does not catch.
    try:
        import torch
    except (ImportError, OSError):
        pytest.skip("torch cannot be loaded in this environment")

    prices = _price_series(150, seed=6)

    def _broken_lstm(*args, **kwargs):
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(torch.nn, "LSTM", _broken_lstm)
    result = lstm_forecast(prices, horizon=10)
    expected = naive_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


def test_theta_forecast_band_starts_at_one_step_error_scale():
    # Random walk with unit-variance steps: the first-step 95% half-width
    # should be ~1.96, like naive/ETS, not the much larger spread of the
    # series around its linear trend.
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=750)
    prices = pd.Series(100 + np.cumsum(rng.normal(0, 1, 750)), index=idx)
    result = theta_forecast(prices, horizon=10)
    first_half_width = (result["upper"].iloc[0] - result["forecast"].iloc[0]) / 1.96
    assert first_half_width == pytest.approx(1.0, rel=0.15)


def test_lstm_forecast_falls_back_to_naive_when_torch_cannot_be_imported(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    prices = _price_series(MIN_HISTORY_POINTS_FOR_LSTM + 50, seed=3)
    result = lstm_forecast(prices, horizon=10)
    expected = naive_forecast(prices, horizon=10)
    pd.testing.assert_series_equal(result["forecast"], expected["forecast"])


@pytest.mark.parametrize("model_fn", [ets_forecast, theta_forecast])
def test_forecast_ignores_leading_missing_prices_of_a_late_listed_asset(model_fn):
    # The fan chart passes one training column as is; a late listing gives it
    # leading NaNs. The forecast must match the one on the traded prices only.
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2022-01-03", periods=200)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.015, 200)), index=index)
    late_listed = prices.copy()
    late_listed.iloc[:100] = np.nan

    with_gap = model_fn(late_listed, 10)
    traded_only = model_fn(prices.iloc[100:], 10)

    for key in ("forecast", "lower", "upper"):
        assert with_gap[key].notna().all()
        pd.testing.assert_series_equal(with_gap[key], traded_only[key])
