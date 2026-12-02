import numpy as np

from backend.forecasting.evaluation import compute_metrics, empirical_error_quantiles, interval_coverage


def test_metrics_known_values():
    a = np.array([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 190.0, 330.0, 400.0])
    m = compute_metrics(a, p)
    assert np.isclose(m["mae"], 12.5)
    assert np.isclose(m["rmse"], np.sqrt((100 + 100 + 900) / 4))
    assert np.isclose(m["mape"], np.mean([10 / 100, 10 / 200, 30 / 300, 0]) * 100)
    assert np.isclose(m["smape"], np.mean([20 / 210, 20 / 390, 60 / 630, 0]) * 100)


def test_metrics_respect_validity_mask_and_nan():
    a = np.array([1.0, 2.0, np.nan, 4.0])
    p = np.array([1.0, 3.0, 5.0, 0.0])
    m = compute_metrics(a, p, valid=np.array([True, True, True, False]))
    assert m["n"] == 2 and np.isclose(m["mae"], 0.5)


def test_empirical_intervals_and_coverage():
    rng = np.random.default_rng(0)
    errors = rng.normal(0, 100, size=(200, 48))
    lo, hi = empirical_error_quantiles(errors, level=0.9)
    assert lo.shape == (48,) and np.all(lo < 0) and np.all(hi > 0)
    assert np.allclose(hi, 164, rtol=0.15)  # ~1.645 sigma
    forecast = np.zeros((500, 168))
    actual = rng.normal(0, 100, size=(500, 168))
    lo, hi = empirical_error_quantiles(rng.normal(0, 100, size=(500, 168)), 0.9)
    cov = interval_coverage(actual, forecast + lo, forecast + hi)
    assert abs(cov["168"]["coverage"] - 0.9) < 0.02
