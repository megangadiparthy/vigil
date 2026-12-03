"""Read Oura Ring data (API v2) into one row per night.

Two ways in:
  * load_oura_json(sleep_json, readiness_json): JSON you already saved from the
    /v2/usercollection/sleep and /v2/usercollection/daily_readiness endpoints.
  * fetch_oura(access_token, start, end): calls the API directly. Oura retired
    personal access tokens in December 2025, so this needs an OAuth2 access token
    from an app you register at cloud.ouraring.com.

Field names follow Oura's published OpenAPI spec (v1.37): sleep documents carry
day, type, lowest_heart_rate, average_hrv, average_breath and
total_sleep_duration; daily readiness carries temperature_deviation.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from ..metrics import ALL_METRICS

API = "https://api.ouraring.com/v2/usercollection"


def _documents(source: str | Path | dict | list | None) -> list[dict[str, Any]]:
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text())
    if isinstance(source, dict):
        return list(source.get("data", []))
    return list(source)


def _main_sleep(periods: list[dict[str, Any]]) -> dict[str, Any]:
    """Oura marks the main overnight sleep as type 'long_sleep'; else take the longest."""
    longs = [p for p in periods if p.get("type") == "long_sleep"]
    pool = longs or periods
    return max(pool, key=lambda p: p.get("total_sleep_duration") or 0)


def load_oura_json(sleep_json, readiness_json=None) -> pd.DataFrame:
    by_day: dict[str, list[dict]] = defaultdict(list)
    for doc in _documents(sleep_json):
        if doc.get("type") == "deleted":
            continue
        by_day[doc["day"]].append(doc)

    temp_by_day = {
        doc["day"]: doc.get("temperature_deviation")
        for doc in _documents(readiness_json)
        if doc.get("temperature_deviation") is not None
    }

    rows: dict[str, dict[str, float | None]] = {}
    for day, periods in by_day.items():
        s = _main_sleep(periods)
        duration = s.get("total_sleep_duration")
        temp = temp_by_day.get(day)
        if temp is None:  # sleep documents can carry a readiness block too
            temp = (s.get("readiness") or {}).get("temperature_deviation")
        rows[day] = {
            "resting_hr": s.get("lowest_heart_rate"),
            "hrv": s.get("average_hrv"),
            "resp_rate": s.get("average_breath"),
            "temp": temp,
            "sleep_hours": duration / 3600.0 if duration else None,
        }
    for day, temp in temp_by_day.items():
        rows.setdefault(day, {"temp": temp})

    if not rows:
        return pd.DataFrame(columns=ALL_METRICS, index=pd.DatetimeIndex([], name="night"))
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index = pd.to_datetime(df.index)
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", name="night")
    return df.reindex(full).reindex(columns=ALL_METRICS).astype(float)


def _get_all(path: str, token: str, start: str, end: str) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    params = {"start_date": start, "end_date": end}
    while True:
        url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            page = json.load(resp)
        docs.extend(page.get("data", []))
        if not page.get("next_token"):
            return docs
        params["next_token"] = page["next_token"]


def fetch_oura(access_token: str, start: str, end: str) -> pd.DataFrame:
    """Download sleep + readiness for [start, end] (YYYY-MM-DD) and convert."""
    sleep = _get_all("sleep", access_token, start, end)
    readiness = _get_all("daily_readiness", access_token, start, end)
    return load_oura_json(sleep, readiness)
