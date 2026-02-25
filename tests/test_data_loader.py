"""Tests for src/data_loader.py -- data loading and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DEFAULT_FORCING_VARS,
    DEFAULT_SEQ_LENGTH,
    DEFAULT_TARGET,
    Normalizer,
    create_sequences,
    create_tabular_features,
    spatial_split,
    temporal_split,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df():
    """A simple daily DataFrame mimicking CAMELS-CH structure."""
    n = 400
    dates = pd.date_range("2000-01-01", periods=n, freq="D")
    rng = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "precipitation": rng.exponential(3.0, n),
            "temperature_mean": 10 + 5 * np.sin(np.arange(n) * 2 * np.pi / 365),
            "temperature_min": 5 + 5 * np.sin(np.arange(n) * 2 * np.pi / 365),
            "temperature_max": 15 + 5 * np.sin(np.arange(n) * 2 * np.pi / 365),
            "pet": rng.uniform(0.5, 4.0, n),
            "discharge_spec": rng.exponential(2.0, n),
        },
        index=dates,
    )
    return df


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

class TestNormalizer:
    def test_zscore_roundtrip(self):
        data = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0]])
        norm = Normalizer(method="zscore")
        transformed = norm.fit_transform(data)
        recovered = norm.inverse_transform(transformed)
        np.testing.assert_allclose(recovered, data, atol=1e-5)

    def test_log_zscore_roundtrip_all_columns(self):
        """Backward compat: log_columns=None logs everything."""
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        norm = Normalizer(method="log_zscore")
        transformed = norm.fit_transform(data)
        recovered = norm.inverse_transform(transformed)
        np.testing.assert_allclose(recovered, data, atol=1e-5)

    def test_log_zscore_selective_columns(self):
        """Only specified columns should be log-transformed."""
        data = np.array([
            [1.0, -5.0],
            [3.0, 10.0],
            [5.0, 15.0],
        ])
        # Only column 0 (precip-like) gets log; column 1 (temp-like) does not
        norm = Normalizer(method="log_zscore", log_columns=[0])
        transformed = norm.fit_transform(data)
        recovered = norm.inverse_transform(transformed)
        np.testing.assert_allclose(recovered, data, atol=1e-5)

    def test_log_zscore_selective_preserves_negative(self):
        """Temperature (not logged) can go negative without issue."""
        data = np.array([
            [2.0, -10.0],
            [4.0, -5.0],
            [6.0, 0.0],
        ])
        norm = Normalizer(method="log_zscore", log_columns=[0])
        transformed = norm.fit_transform(data)
        recovered = norm.inverse_transform(transformed)
        np.testing.assert_allclose(recovered, data, atol=1e-5)

    def test_zscore_mean_std(self):
        data = np.array([[0.0], [2.0], [4.0]])
        norm = Normalizer(method="zscore")
        transformed = norm.fit_transform(data)
        assert np.abs(transformed.mean()) < 1e-5
        assert np.abs(transformed.std() - 1.0) < 0.2  # ddof tolerance

    def test_zero_variance_column(self):
        data = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
        norm = Normalizer(method="zscore")
        transformed = norm.fit_transform(data)
        # Constant column should not produce inf/nan
        assert np.all(np.isfinite(transformed))

    def test_transform_before_fit_raises(self):
        norm = Normalizer()
        with pytest.raises(RuntimeError, match="not been fitted"):
            norm.transform(np.array([1.0, 2.0]))

    def test_inverse_before_fit_raises(self):
        norm = Normalizer()
        with pytest.raises(RuntimeError, match="not been fitted"):
            norm.inverse_transform(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------

class TestTemporalSplit:
    def test_no_overlap(self, sample_df):
        splits = temporal_split(sample_df, "2000-06-30", "2000-09-30")
        all_dates = set(splits["train"].index) | set(splits["val"].index) | set(splits["test"].index)
        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total == len(all_dates)  # no duplicates

    def test_train_before_val_before_test(self, sample_df):
        splits = temporal_split(sample_df, "2000-06-30", "2000-09-30")
        assert splits["train"].index.max() < splits["val"].index.min()
        assert splits["val"].index.max() < splits["test"].index.min()

    def test_covers_all_data(self, sample_df):
        splits = temporal_split(sample_df, "2000-06-30", "2000-09-30")
        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total == len(sample_df)


# ---------------------------------------------------------------------------
# Spatial split
# ---------------------------------------------------------------------------

class TestSpatialSplit:
    def test_no_overlap(self):
        ids = [f"basin_{i}" for i in range(50)]
        splits = spatial_split(ids, test_fraction=0.2, val_fraction=0.1)
        all_ids = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
        assert len(all_ids) == len(ids)

    def test_reproducible(self):
        ids = list(range(100))
        s1 = spatial_split(ids, seed=42)
        s2 = spatial_split(ids, seed=42)
        assert s1["test"] == s2["test"]

    def test_different_seed(self):
        ids = list(range(100))
        s1 = spatial_split(ids, seed=42)
        s2 = spatial_split(ids, seed=99)
        assert s1["test"] != s2["test"]


# ---------------------------------------------------------------------------
# create_sequences
# ---------------------------------------------------------------------------

class TestCreateSequences:
    def test_output_shapes(self, sample_df):
        seq_len = 30
        X, y, dates = create_sequences(sample_df, seq_length=seq_len)
        assert X.ndim == 3
        assert X.shape[1] == seq_len
        assert X.shape[2] == len([v for v in DEFAULT_FORCING_VARS if v in sample_df.columns])
        assert len(y) == len(X)
        assert len(dates) == len(X)

    def test_forecast_horizon_0(self, sample_df):
        """horizon=0 should give the same result as the original behavior."""
        X0, y0, d0 = create_sequences(sample_df, seq_length=30, forecast_horizon=0)
        X1, y1, d1 = create_sequences(sample_df, seq_length=30)
        np.testing.assert_array_equal(X0, X1)
        np.testing.assert_array_equal(y0, y1)

    def test_forecast_horizon_positive(self, sample_df):
        """horizon=7 should shift targets 7 days forward."""
        seq_len = 30
        X0, y0, d0 = create_sequences(sample_df, seq_length=seq_len, forecast_horizon=0)
        X7, y7, d7 = create_sequences(sample_df, seq_length=seq_len, forecast_horizon=7)
        # With horizon=7 we lose 7 samples at the end
        assert len(X7) < len(X0)
        # First input window should be identical
        np.testing.assert_array_equal(X0[0], X7[0])
        # But targets should differ (shifted by 7 days)
        assert y0[0] != y7[0]

    def test_missing_target_raises(self, sample_df):
        with pytest.raises(ValueError, match="not found"):
            create_sequences(sample_df, target_var="nonexistent")

    def test_missing_forcing_raises(self, sample_df):
        with pytest.raises(ValueError, match="None of"):
            create_sequences(sample_df, forcing_vars=["nonexistent"])

    def test_stride(self, sample_df):
        X1, _, _ = create_sequences(sample_df, seq_length=30, stride=1)
        X5, _, _ = create_sequences(sample_df, seq_length=30, stride=5)
        assert len(X5) < len(X1)


# ---------------------------------------------------------------------------
# create_tabular_features
# ---------------------------------------------------------------------------

class TestCreateTabularFeatures:
    def test_has_lag_columns(self, sample_df):
        result = create_tabular_features(sample_df)
        assert "precipitation_lag1" in result.columns
        assert "precipitation_lag30" in result.columns

    def test_has_rolling_columns(self, sample_df):
        result = create_tabular_features(sample_df)
        assert "precipitation_roll_mean_7d" in result.columns

    def test_has_calendar_features(self, sample_df):
        result = create_tabular_features(sample_df)
        assert "doy_sin" in result.columns
        assert "doy_cos" in result.columns

    def test_has_api(self, sample_df):
        result = create_tabular_features(sample_df)
        assert "api_30d" in result.columns

    def test_custom_api_decay(self, sample_df):
        r1 = create_tabular_features(sample_df, api_decay=0.5)
        r2 = create_tabular_features(sample_df, api_decay=0.99)
        # Different decay should give different API values
        assert not np.allclose(r1["api_30d"].values, r2["api_30d"].values)

    def test_no_nan_in_output(self, sample_df):
        result = create_tabular_features(sample_df)
        assert not result.isna().any().any()

    def test_missing_vars_raises(self, sample_df):
        with pytest.raises(ValueError, match="None of"):
            create_tabular_features(sample_df, forcing_vars=["nonexistent"])
