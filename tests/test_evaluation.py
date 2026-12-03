"""Tests for src/evaluation.py -- model evaluation and comparison."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    _evaluate_per_basin,
    bootstrap_confidence_intervals,
    evaluate_model,
    paired_nse_block_bootstrap,
    select_aligned_predictions,
    wilcoxon_test,
)


def test_comparison_uses_shared_test_dates_and_observations():
    dates = pd.date_range("2020-01-01", periods=5)
    first = pd.DataFrame(
        {
            "basin_id": ["A"] * 5,
            "date": dates,
            "observed": [1.0, 2.0, 3.0, 4.0, 5.0],
            "predicted": [1.1, 2.1, 3.1, 4.1, 5.1],
            "split": ["train", "test", "test", "test", "test"],
        }
    )
    second = first.iloc[:4].copy()
    second.loc[2, "observed"] = 400.0
    unrelated = first.assign(basin_id="B")

    result = select_aligned_predictions(
        {"first": first, "second": second, "unrelated": unrelated}, min_rows=2
    )

    assert list(result) == ["first", "second"]
    for frame in result.values():
        assert frame["date"].tolist() == [dates[1], dates[3]]
        assert frame["observed"].tolist() == [2.0, 4.0]


def test_paired_bootstrap_uses_shared_consecutive_days_and_equal_basin_weights():
    days = pd.date_range("2020-01-01", periods=12).append(pd.DatetimeIndex(["2020-01-20"]))
    index = pd.MultiIndex.from_product([["A", "B"], days], names=["basin_id", "date"])
    baseline = index.to_frame(index=False).assign(split="test")
    baseline["observed"] = np.tile(np.arange(1.0, 14.0), 2)
    baseline.loc[baseline["basin_id"].eq("B"), "observed"] *= 2
    baseline["predicted"] = baseline["observed"] + 2
    baseline.loc[baseline["date"].eq(days[-1]), "predicted"] += 1000
    candidate = baseline.assign(predicted=baseline["observed"]).sort_values("date")
    candidate = candidate.loc[~(candidate["basin_id"].eq("B") & candidate["date"].eq(days[0]))]

    result = paired_nse_block_bootstrap(baseline, candidate, block_days=4)

    expected = np.mean([4 / np.var(np.arange(2.0, 13.0)), 4 / np.var(np.arange(2.0, 13.0) * 2)])
    assert result["gain"] == pytest.approx(expected)
    assert 0 < result["lower"] <= result["upper"]
    assert result["basins"] == 2
    assert result["days"] == 11
    reverse = paired_nse_block_bootstrap(candidate, baseline, block_days=4)
    assert reverse["gain"] == pytest.approx(-result["gain"])
    assert reverse["upper"] == pytest.approx(-result["lower"])


def test_paired_bootstrap_rejects_records_without_consecutive_blocks():
    frame = pd.DataFrame(
        {
            "basin_id": "A",
            "date": pd.date_range("2020-01-01", periods=24, freq="2D"),
            "observed": np.arange(24.0),
            "predicted": np.arange(24.0),
            "split": "test",
        }
    )
    with pytest.raises(ValueError, match="complete blocks"):
        paired_nse_block_bootstrap(frame, frame, block_days=5)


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
