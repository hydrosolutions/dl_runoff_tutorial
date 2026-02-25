"""Tests for src/evaluation.py -- model evaluation and comparison."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    _evaluate_per_basin,
    bootstrap_confidence_intervals,
    evaluate_model,
    wilcoxon_test,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def multi_basin_data():
    """Observed/predicted arrays with basin IDs for 3 basins."""
    rng = np.random.RandomState(42)
    n_per_basin = 100
    basin_ids = np.repeat(["A", "B", "C"], n_per_basin)
    observed = np.concatenate([
        rng.exponential(3.0, n_per_basin),
        rng.exponential(5.0, n_per_basin),
        rng.exponential(1.0, n_per_basin),
    ])
    predicted = observed + rng.normal(0, 0.3, len(observed))
    return observed, predicted, basin_ids


# ---------------------------------------------------------------------------
# evaluate_model
# ---------------------------------------------------------------------------

class TestEvaluateModel:
    def test_overall_single_row(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([1.1, 2.0, 3.1, 3.9, 5.0])
        df = evaluate_model(obs, pred)
        assert len(df) == 1
        assert df.index[0] == "overall"
        assert "nse" in df.columns

    def test_per_basin(self, multi_basin_data):
        obs, pred, bids = multi_basin_data
        df = evaluate_model(obs, pred, basin_ids=bids)
        assert len(df) == 3
        assert set(df.index) == {"A", "B", "C"}

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            evaluate_model(np.array([]), np.array([]))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            evaluate_model(np.array([1.0, 2.0]), np.array([1.0]))

    def test_basin_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            evaluate_model(
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
                basin_ids=np.array(["A"]),
            )


# ---------------------------------------------------------------------------
# _evaluate_per_basin
# ---------------------------------------------------------------------------

class TestEvaluatePerBasin:
    def test_basin_with_one_point_returns_nan(self):
        obs = np.array([1.0, 2.0, 3.0, 99.0])
        pred = np.array([1.0, 2.0, 3.0, 99.0])
        bids = np.array(["A", "A", "A", "B"])  # B has only 1 point
        df = _evaluate_per_basin(obs, pred, bids)
        assert np.isnan(df.loc["B", "nse"])
        assert np.isfinite(df.loc["A", "nse"])

    def test_all_basins_present(self, multi_basin_data):
        obs, pred, bids = multi_basin_data
        df = _evaluate_per_basin(obs, pred, bids)
        assert set(df.index) == {"A", "B", "C"}


# ---------------------------------------------------------------------------
# bootstrap_confidence_intervals
# ---------------------------------------------------------------------------

class TestBootstrapCI:
    def test_perfect_prediction(self):
        obs = np.arange(1.0, 51.0)
        ci = bootstrap_confidence_intervals(obs, obs, n_bootstrap=100, seed=42)
        assert ci["nse_mean"] == pytest.approx(1.0, abs=0.05)
        assert ci["nse_lower"] > 0.9

    def test_ci_ordering(self):
        rng = np.random.RandomState(42)
        obs = rng.exponential(3.0, 200)
        pred = obs + rng.normal(0, 0.5, 200)
        ci = bootstrap_confidence_intervals(obs, pred, n_bootstrap=500)
        assert ci["nse_lower"] <= ci["nse_mean"] <= ci["nse_upper"]
        assert ci["kge_lower"] <= ci["kge_mean"] <= ci["kge_upper"]

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            bootstrap_confidence_intervals(np.array([]), np.array([]))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            bootstrap_confidence_intervals(np.array([1.0]), np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# wilcoxon_test
# ---------------------------------------------------------------------------

class TestWilcoxonTest:
    def test_identical_metrics_raises(self):
        vals = np.array([0.8, 0.7, 0.9, 0.6])
        with pytest.raises(ValueError, match="non-tied"):
            wilcoxon_test(vals, vals)

    def test_different_metrics(self):
        a = np.array([0.8, 0.7, 0.9, 0.6, 0.85, 0.75])
        b = np.array([0.5, 0.4, 0.6, 0.3, 0.55, 0.45])
        result = wilcoxon_test(a, b)
        assert "p_value" in result
        assert "significant" in result
        assert result["significant"] is True  # clearly different

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            wilcoxon_test(np.array([0.8, 0.7]), np.array([0.5]))
