"""Read SAPPHIRE discharge records and prepare daily inputs for the Nepal exercise."""

import json
from http.client import HTTPSConnection
from urllib.parse import urlencode, urlsplit
from uuid import UUID

import numpy as np
import pandas as pd


def _read_sapphire_discharge_json(
    api_base: str, api_key: str, station_id: str, start: str, end: str, *,
    provisional_rating: bool = False,
) -> tuple[str, object]:
    base = urlsplit(api_base.rstrip("/"))
    if (
        base.scheme != "https"
        or not base.hostname
        or base.username is not None
        or base.password is not None
        or not base.path.endswith("/api/v1")
        or base.query
        or base.fragment
    ):
        raise ValueError("Use the HTTPS API base ending in /api/v1 supplied by your administrator.")
    if not api_key or any(character.isspace() for character in api_key):
        raise ValueError("Set SAPPHIRE_API_KEY to your personal API key.")
    station = UUID(station_id)
    bounds = [pd.Timestamp(value) for value in (start, end)]
    if any(bound.tzinfo is None for bound in bounds) or not bounds[0] < bounds[1]:
        raise ValueError("Supply increasing start and end timestamps with explicit UTC offsets.")
    parameters = {
        "parameter": "discharge",
        "start": bounds[0].isoformat(),
        "end": bounds[1].isoformat(),
    }
    endpoint = "observations"
    if provisional_rating:
        if bounds[1] - bounds[0] > pd.Timedelta(days=7):
            raise ValueError("Choose a rating history window of at most seven days.")
        endpoint = "observation-history"
        parameters.update(resolution="native", data_use="provisional_rating")
    path = f"{base.path}/stations/{station}/{endpoint}?{urlencode(parameters)}"
    connection = HTTPSConnection(base.hostname, base.port, timeout=30)
    try:
        connection.request(
            "GET", path, headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        )
        response = connection.getresponse()
        if provisional_rating and response.status == 403:
            raise ValueError(
                "SAPPHIRE Flow returned HTTP 403. Provisional rating history requires "
                "a reviewer or administrator key with access to the station."
            )
        if response.status != 200:
            raise ValueError(
                f"SAPPHIRE Flow returned HTTP {response.status}. Check the API base, "
                "station UUID, time window and key scope with your administrator."
            )
        return str(station), json.load(response)
    finally:
        connection.close()


def read_sapphire_discharge(
    api_base: str, api_key: str, station_id: str, start: str, end: str
) -> pd.DataFrame:
    """Read stored discharge at its native timestamps through SAPPHIRE Flow."""
    station, records = _read_sapphire_discharge_json(api_base, api_key, station_id, start, end)
    if not isinstance(records, list):
        raise ValueError("Expected an array of stored discharge observations.")
    if not records:
        raise ValueError(
            "No stored discharge is visible for that station and window. "
            "Use the synthetic example or a provider-approved daily discharge CSV."
        )
    frame = pd.DataFrame.from_records(records)
    required = {"station_id", "timestamp", "parameter", "value", "source", "qc_status"}
    if (
        not required.issubset(frame.columns)
        or not frame["station_id"].eq(station).all()
        or not frame["parameter"].eq("discharge").all()
    ):
        raise ValueError("The API response does not match the requested station and parameter.")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True)
    return frame.sort_values("timestamp")


def read_sapphire_rating_history(
    api_base: str, api_key: str, station_id: str, start: str, end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Read native provisional Q, its rating-curve metadata, and API availability."""
    station, payload = _read_sapphire_discharge_json(
        api_base, api_key, station_id, start, end, provisional_rating=True,
    )
    if not isinstance(payload, dict) or any(
        payload.get(field) != expected
        for field, expected in {
            "station_id": station,
            "parameter": "discharge",
            "resolution": "native",
            "unit": "m³/s",
            "derived_basis": "stored_worker_result",
        }.items()
    ):
        raise ValueError("Expected native rating-derived discharge for this station in m³/s.")

    series = payload.get("series")
    curves = payload.get("curves")
    if (
        not isinstance(series, list)
        or len(series) != 1
        or not isinstance(series[0], dict)
        or (series[0].get("source"), series[0].get("data_use")) != (
            "rating_derived", "provisional_rating",
        )
        or not isinstance(curves, dict)
    ):
        raise ValueError("Expected a single provisional rating series and its curve catalogue.")

    records = series[0].get("points")
    availability = series[0].get("availability")
    if not isinstance(records, list) or availability not in (
        "available", "no_source", "no_eligible_result",
    ):
        raise ValueError("The API did not return rating-history points and availability.")

    columns = [
        "timestamp", "value", "outcome", "source_qc_status", "source_assessment",
        "warnings", "reasons", "curve_refs",
    ]
    points = pd.DataFrame.from_records(records, columns=columns)
    points["timestamp"] = pd.to_datetime(points["timestamp"], format="ISO8601", utc=True)
    points["value"] = pd.to_numeric(points["value"], errors="raise")
    accepted = points["outcome"].eq("accepted")
    estimates = points.loc[accepted, "value"]
    curve_refs = points.loc[accepted, "curve_refs"]
    if (
        points["timestamp"].isna().any()
        or not points["outcome"].isin(["accepted", "held", "rejected"]).all()
        or points["value"].notna().ne(accepted).any()
        or not (np.isfinite(estimates) & estimates.ge(0)).all()
        or any(
            not isinstance(refs, list) or not refs
            or any(not isinstance(ref, str) or ref not in curves for ref in refs)
            for refs in curve_refs
        )
        or (availability == "available") != accepted.any()
    ):
        raise ValueError("The rating history contains inconsistent points or missing curve provenance.")

    catalogue = pd.DataFrame.from_dict(curves, orient="index").rename_axis("curve_ref").reset_index()
    return (
        points.rename(columns={"value": "discharge_m3s"}).sort_values("timestamp"),
        catalogue,
        availability,
    )


def sapphire_daily_discharge(observations: pd.DataFrame) -> pd.DataFrame:
    """Map provider-confirmed daily discharge to calendar days in Nepal."""
    dates = observations["timestamp"].dt.tz_convert("Asia/Kathmandu").dt.normalize()
    if dates.duplicated().any():
        raise ValueError(
            "Multiple readings occur on at least one Nepal calendar day. "
            "Use a provider-approved daily-mean CSV for subdaily or overlapping records."
        )
    if observations["source"].nunique(dropna=False) != 1:
        raise ValueError("Use a daily-mean CSV from one documented discharge source.")

    usable = observations["qc_status"].isin(["qc_passed", "raw", "qc_unchecked"])
    return pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "discharge_m3s": observations["value"].where(usable),
        }
    )


def prepare_daily_discharge(frame: pd.DataFrame, area_km2: float) -> pd.Series:
    """Convert daily discharge to specific runoff and retain absent dates as gaps."""
    if not np.isfinite(area_km2) or area_km2 <= 0:
        raise ValueError("Catchment area must be a positive number in km².")
    if not {"date", "discharge_m3s"}.issubset(frame.columns) or frame.empty:
        raise ValueError("Daily data must have date and discharge_m3s columns and at least one row.")
    dates = frame["date"].astype("string")
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all():
        raise ValueError("Dates must represent local calendar days in YYYY-MM-DD format.")
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y-%m-%d"), name="date")
    if index.has_duplicates:
        raise ValueError("Daily data must have at most one observation per date.")
    values = pd.to_numeric(frame["discharge_m3s"], errors="raise").to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values) | (values < 0)] = np.nan
    specific = pd.Series(values * 86.4 / area_km2, index=index, name="runoff_mm_day")
    return specific.sort_index().asfreq("D")
