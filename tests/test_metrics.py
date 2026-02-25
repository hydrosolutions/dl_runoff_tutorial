"""Tests for src/metrics.py -- hydrological evaluation metrics."""

import numpy as np
import pytest

from src.metrics import (
    compute_all_metrics,
    fdc_error,
    flow_duration_curve,
    kge,
    mae,
    nse,
    nse_log,
    pbias,
    peak_flow_error,
    rmse,
    water_balance_error,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def perfect_pair():
    """Observed and predicted arrays that are identical."""
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    return obs, obs.copy()


@pytest.fixture
def simple_pair():
    """A simple obs/pred pair with known offset."""
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred = np.array([1.1, 2.2, 2.9, 4.1, 5.0])
    return obs, pred


# ---------------------------------------------------------------------------
# NSE
# ---------------------------------------------------------------------------

class TestNSE:
    def test_perfect_prediction(self, perfect_pair):
        obs, pred = perfect_pair
        assert nse(obs, pred) == pytest.approx(1.0)

    def test_mean_prediction(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.full_like(obs, obs.mean())
        assert nse(obs, pred) == pytest.approx(0.0)

    def test_worse_than_mean(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        assert nse(obs, pred) < 0.0

    def test_nan_in_obs(self):
        obs = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
        pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = nse(obs, pred)
        assert not np.isnan(result)  # NaN pair should be masked out

    def test_all_nan(self):
        obs = np.array([np.nan, np.nan])
        pred = np.array([np.nan, np.nan])
        assert np.isnan(nse(obs, pred))

    def test_constant_obs(self):
        obs = np.array([3.0, 3.0, 3.0, 3.0])
        pred = np.array([3.0, 3.0, 3.0, 3.0])
        # ss_tot = 0, should return nan
        assert np.isnan(nse(obs, pred))

    def test_empty_arrays(self):
        assert np.isnan(nse(np.array([]), np.array([])))

    def test_single_value(self):
        # With a single value, variance of obs is 0
        assert np.isnan(nse(np.array([5.0]), np.array([5.0])))


# ---------------------------------------------------------------------------
# NSE log
# ---------------------------------------------------------------------------

class TestNSELog:
    def test_perfect_prediction(self, perfect_pair):
        obs, pred = perfect_pair
        assert nse_log(obs, pred) == pytest.approx(1.0)

    def test_negative_predictions_clamped(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([-1.0, 2.0, 3.0, 4.0, 5.0])
        result = nse_log(obs, pred)
        assert np.isfinite(result)  # Should not crash on negative preds

    def test_zero_observations(self):
        obs = np.array([0.0, 0.0, 1.0, 2.0])
        pred = np.array([0.1, 0.0, 1.0, 2.0])
        result = nse_log(obs, pred)
        assert np.isfinite(result)


# ---------------------------------------------------------------------------
# KGE
# ---------------------------------------------------------------------------

class TestKGE:
    def test_perfect_prediction(self, perfect_pair):
        obs, pred = perfect_pair
        result = kge(obs, pred)
        assert result["kge"] == pytest.approx(1.0)
        assert result["r"] == pytest.approx(1.0)
        assert result["alpha"] == pytest.approx(1.0)
        assert result["beta"] == pytest.approx(1.0)

    def test_returns_dict_keys(self, simple_pair):
        obs, pred = simple_pair
        result = kge(obs, pred)
        assert set(result.keys()) == {"kge", "r", "alpha", "beta"}

    def test_insufficient_data(self):
        result = kge(np.array([1.0]), np.array([1.0]))
        assert np.isnan(result["kge"])

    def test_constant_obs(self):
        obs = np.array([3.0, 3.0, 3.0])
        pred = np.array([1.0, 2.0, 3.0])
        result = kge(obs, pred)
        assert np.isnan(result["kge"])


# ---------------------------------------------------------------------------
# PBIAS
# ---------------------------------------------------------------------------

class TestPBIAS:
    def test_no_bias(self, perfect_pair):
        obs, pred = perfect_pair
        assert pbias(obs, pred) == pytest.approx(0.0)

    def test_overestimation(self):
        obs = np.array([1.0, 2.0, 3.0])
        pred = np.array([2.0, 3.0, 4.0])
        assert pbias(obs, pred) > 0

    def test_underestimation(self):
        obs = np.array([2.0, 3.0, 4.0])
        pred = np.array([1.0, 2.0, 3.0])
        assert pbias(obs, pred) < 0

    def test_zero_obs_sum(self):
        obs = np.array([0.0, 0.0])
        pred = np.array([1.0, 1.0])
        assert np.isnan(pbias(obs, pred))


# ---------------------------------------------------------------------------
# RMSE / MAE
# ---------------------------------------------------------------------------

class TestRMSE:
    def test_zero_error(self, perfect_pair):
        obs, pred = perfect_pair
        assert rmse(obs, pred) == pytest.approx(0.0)

    def test_positive(self, simple_pair):
        obs, pred = simple_pair
        assert rmse(obs, pred) > 0

    def test_empty(self):
        assert np.isnan(rmse(np.array([]), np.array([])))


class TestMAE:
    def test_zero_error(self, perfect_pair):
        obs, pred = perfect_pair
        assert mae(obs, pred) == pytest.approx(0.0)

    def test_positive(self, simple_pair):
        obs, pred = simple_pair
        assert mae(obs, pred) > 0


# ---------------------------------------------------------------------------
# Peak flow error
# ---------------------------------------------------------------------------

class TestPeakFlowError:
    def test_perfect(self, perfect_pair):
        obs, pred = perfect_pair
        assert peak_flow_error(obs, pred, top_n=2) == pytest.approx(0.0)

    def test_insufficient_data(self):
        assert np.isnan(peak_flow_error(np.array([1.0]), np.array([1.0]), top_n=5))


# ---------------------------------------------------------------------------
# Flow Duration Curve
# ---------------------------------------------------------------------------

class TestFDC:
    def test_sorted_descending(self):
        values = np.array([3.0, 1.0, 5.0, 2.0, 4.0])
        exc, flows = flow_duration_curve(values)
        assert np.all(np.diff(flows) <= 0)  # sorted descending

    def test_exceedance_range(self):
        values = np.arange(1.0, 101.0)
        exc, _ = flow_duration_curve(values)
        assert exc[0] > 0
        assert exc[-1] < 1


class TestFDCError:
    def test_perfect(self, perfect_pair):
        obs, pred = perfect_pair
        result = fdc_error(obs, pred)
        for v in result.values():
            assert v == pytest.approx(0.0, abs=1e-6) or np.isnan(v)

    def test_returns_segments(self):
        obs = np.random.rand(200)
        pred = obs + np.random.rand(200) * 0.1
        result = fdc_error(obs, pred)
        assert "fdc_0.0_0.1" in result
        assert "fdc_0.1_0.9" in result
        assert "fdc_0.9_1.0" in result


# ---------------------------------------------------------------------------
# compute_all_metrics
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    def test_returns_all_keys(self, simple_pair):
        obs, pred = simple_pair
        result = compute_all_metrics(obs, pred)
        expected_keys = {
            "nse", "nse_log", "kge", "kge_r", "kge_alpha", "kge_beta",
            "pbias", "rmse", "mae", "peak_error_top10",
            "water_balance_error",
        }
        assert expected_keys.issubset(result.keys())

    def test_all_nan_input(self):
        obs = np.array([np.nan, np.nan, np.nan])
        pred = np.array([np.nan, np.nan, np.nan])
        result = compute_all_metrics(obs, pred)
        assert np.isnan(result["nse"])

    def test_negative_discharge(self):
        """Negative predictions should not crash metrics."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([-1.0, 2.0, 3.0, 4.0, 5.0])
        result = compute_all_metrics(obs, pred)
        assert np.isfinite(result["nse"])
        assert np.isfinite(result["rmse"])


# ---------------------------------------------------------------------------
# water_balance_error (alias of pbias)
# ---------------------------------------------------------------------------

class TestWaterBalanceError:
    def test_alias(self, simple_pair):
        obs, pred = simple_pair
        assert water_balance_error(obs, pred) == pbias(obs, pred)
