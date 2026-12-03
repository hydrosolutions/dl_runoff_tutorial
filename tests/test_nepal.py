import io
import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

from src.nepal import (
    prepare_daily_discharge,
    read_sapphire_discharge,
    read_sapphire_rating_history,
    sapphire_daily_discharge,
)


STATION = "00000000-0000-4000-8000-000000000001"


def test_sapphire_discharge_uses_documented_read_contract(monkeypatch):
    records = [
        {
            "station_id": STATION,
            "timestamp": "2024-06-01T18:15:00Z",
            "parameter": "discharge",
            "value": 10.0,
            "source": "supplied",
            "qc_status": "qc_passed",
        },
        {
            "station_id": STATION,
            "timestamp": "2024-06-03T18:15:00Z",
            "parameter": "discharge",
            "value": 999.0,
            "source": "supplied",
            "qc_status": "qc_failed",
        },
    ]

    class FakeConnection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("example.org", None, 30)

        def request(self, method, path, headers):
            assert method == "GET"
            assert path.startswith(f"/api/v1/stations/{STATION}/observations?parameter=discharge&")
            assert "start=2024-06-01T00%3A00%3A00%2B00%3A00" in path
            assert "end=2024-06-05T00%3A00%3A00%2B00%3A00" in path
            assert headers["Authorization"] == "Bearer example-key"
            assert "example-key" not in path

        def getresponse(self):
            result = io.StringIO(json.dumps(records))
            result.status = 200
            return result

        def close(self):
            pass

    monkeypatch.setattr("src.nepal.HTTPSConnection", FakeConnection)
    frame = read_sapphire_discharge(
        "https://example.org/api/v1", "example-key", STATION,
        "2024-06-01T00:00:00Z", "2024-06-05T00:00:00Z",
    )
    daily = prepare_daily_discharge(sapphire_daily_discharge(frame), area_km2=100)
    assert daily.index.tolist() == list(pd.date_range("2024-06-02", "2024-06-04"))
    np.testing.assert_allclose(daily.to_numpy(), [8.64, np.nan, np.nan])


def test_sapphire_exercise_rejects_subdaily_readings():
    observations = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-01T00:00:00Z", "2024-06-01T01:00:00Z"]),
            "value": [11.0, 9.0],
            "source": "supplied",
            "qc_status": "qc_passed",
        }
    )
    with pytest.raises(ValueError, match="Multiple readings"):
        sapphire_daily_discharge(observations)


@pytest.mark.parametrize("availability", ["available", "no_source"])
def test_rating_history_preserves_native_values_and_provenance(monkeypatch, availability):
    ref = "a" * 64
    records = [
        {
            "timestamp": "2026-11-15T23:50:00Z",
            "value": 16.7,
            "outcome": "accepted",
            "source_qc_status": "raw",
            "source_assessment": "unassessed",
            "warnings": ["qc_unassessed", "rating_expired_at_measurement"],
            "reasons": [],
            "curve_refs": [ref],
        },
        {
            "timestamp": "2026-11-15T23:55:00Z",
            "value": None,
            "outcome": "held",
            "source_qc_status": "raw",
            "source_assessment": "unassessed",
            "warnings": [],
            "reasons": ["source_changed"],
            "curve_refs": [],
        },
    ]
    curves = {
        ref: {
            "curve_id": "example-curve",
            "version": "2",
            "valid_from": "2024-01-01T00:00:00Z",
            "valid_to": "2025-01-01T00:00:00Z",
        }
    }
    payload = {
        "station_id": STATION,
        "parameter": "discharge",
        "resolution": "native",
        "unit": "m³/s",
        "derived_basis": "stored_worker_result",
        "series": [{
            "source": "rating_derived",
            "data_use": "provisional_rating",
            "availability": availability,
            "points": records if availability == "available" else [],
        }],
        "curves": curves if availability == "available" else {},
    }

    class FakeConnection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("example.org", None, 30)

        def request(self, method, path, headers):
            url = urlsplit(path)
            assert method == "GET"
            assert url.path == f"/api/v1/stations/{STATION}/observation-history"
            assert parse_qs(url.query) == {
                "parameter": ["discharge"],
                "start": ["2026-11-15T00:00:00+00:00"],
                "end": ["2026-11-16T00:00:00+00:00"],
                "resolution": ["native"],
                "data_use": ["provisional_rating"],
            }
            assert headers["Authorization"] == "Bearer example-key"
            assert "example-key" not in path

        def getresponse(self):
            result = io.StringIO(json.dumps(payload))
            result.status = 200
            return result

        def close(self):
            pass

    monkeypatch.setattr("src.nepal.HTTPSConnection", FakeConnection)
    points, catalogue, response_availability = read_sapphire_rating_history(
        "https://example.org/api/v1", "example-key", STATION,
        "2026-11-15T00:00:00Z", "2026-11-16T00:00:00Z",
    )
    assert response_availability == availability
    if availability == "no_source":
        assert points.empty and catalogue.empty
    else:
        np.testing.assert_allclose(points["discharge_m3s"], [16.7, np.nan])
        assert points["outcome"].tolist() == ["accepted", "held"]
        assert points["warnings"].tolist() == [records[0]["warnings"], []]
        assert points["reasons"].tolist() == [[], records[1]["reasons"]]
        assert points["curve_refs"].tolist() == [[ref], []]
        assert catalogue.loc[0, "curve_ref"] == ref
        assert catalogue.loc[0, "version"] == "2"


def test_rating_history_rejects_a_window_longer_than_seven_days(monkeypatch):
    def unexpected_connection(*args):
        raise AssertionError("Date bounds must be checked before connecting.")

    monkeypatch.setattr("src.nepal.HTTPSConnection", unexpected_connection)
    with pytest.raises(ValueError, match="at most seven days"):
        read_sapphire_rating_history(
            "https://example.org/api/v1", "example-key", STATION,
            "2026-11-01T00:00:00Z", "2026-11-09T00:00:00Z",
        )
