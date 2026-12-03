"""Read an Apple Health export (export.xml) into one row per night.

On iPhone: Health app > your profile picture > Export All Health Data. Unzip it
and point Vigil at apple_health_export/export.xml. Exports are often hundreds of
megabytes, so this streams the file instead of loading it into memory.

A "night" is keyed by the date you woke up. A sample belongs to night D if its
local time falls between noon on D-1 and noon on D.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import ALL_METRICS

# HealthKit record type -> (vigil metric, how to read it)
QUANTITY_TYPES = {
    "HKQuantityTypeIdentifierRestingHeartRate": "resting_hr",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRespiratoryRate": "resp_rate",
    "HKQuantityTypeIdentifierAppleSleepingWristTemperature": "temp",
    "HKQuantityTypeIdentifierOxygenSaturation": "spo2",
}
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"

# These are spot samples taken through the day. Daytime values mostly reflect
# activity, so only samples taken overnight are used.
OVERNIGHT_ONLY = {"hrv", "resp_rate", "spo2"}
NIGHT_START_HOUR, NIGHT_END_HOUR = 21, 10


def _parse_local(ts: str) -> datetime:
    """'2026-03-01 07:12:44 -0800' -> local wall-clock time (offset dropped)."""
    return datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S")


def night_of(local: datetime) -> date:
    """Noon-to-noon window, keyed by the wake-up date."""
    return (local - timedelta(hours=12)).date() + timedelta(days=1)


def _is_overnight(local: datetime) -> bool:
    return local.hour >= NIGHT_START_HOUR or local.hour < NIGHT_END_HOUR


def _convert(metric: str, value: float, unit: str) -> float:
    if metric == "spo2" and value <= 1.0:  # HealthKit stores 0.97 for 97 %
        return value * 100.0
    if metric == "temp" and unit.lower() in {"degf", "°f"}:
        return (value - 32.0) * 5.0 / 9.0
    return value


def load_apple_health(path: str | Path) -> pd.DataFrame:
    """Return a DataFrame indexed by night (one row per calendar day)."""
    samples: dict[str, dict[date, list[float]]] = defaultdict(lambda: defaultdict(list))
    # sleep seconds per night per source, so iPhone and Watch are not added together
    sleep: dict[date, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    root = None
    for event, elem in ET.iterparse(str(path), events=("start", "end")):
        if event == "start":
            if root is None:
                root = elem
            continue
        if elem.tag != "Record":
            continue
        rtype = elem.get("type", "")
        try:
            if rtype in QUANTITY_TYPES:
                metric = QUANTITY_TYPES[rtype]
                start = _parse_local(elem.get("startDate", ""))
                end = _parse_local(elem.get("endDate", ""))
                # Resting HR is a daily summary that starts at midnight; temperature
                # spans the whole sleep. Both are keyed by when they end/start the day.
                stamp = end if metric == "temp" else start
                if metric in OVERNIGHT_ONLY and not _is_overnight(stamp):
                    continue
                value = _convert(metric, float(elem.get("value")), elem.get("unit", ""))
                samples[metric][night_of(stamp)].append(value)
            elif rtype == SLEEP_TYPE and "Asleep" in elem.get("value", ""):
                start = _parse_local(elem.get("startDate", ""))
                end = _parse_local(elem.get("endDate", ""))
                seconds = max(0.0, (end - start).total_seconds())
                sleep[night_of(end)][elem.get("sourceName", "unknown")] += seconds
        except (TypeError, ValueError):
            pass  # malformed record: skip it rather than fail the whole export
        finally:
            # Drop finished records so memory stays flat on multi-GB exports.
            root.clear()

    rows: dict[date, dict[str, float]] = defaultdict(dict)
    for metric, by_night in samples.items():
        for night, values in by_night.items():
            rows[night][metric] = float(np.median(values))
    for night, by_source in sleep.items():
        rows[night]["sleep_hours"] = max(by_source.values()) / 3600.0

    return _to_frame(rows)


def _to_frame(rows: dict[date, dict[str, float]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=ALL_METRICS, index=pd.DatetimeIndex([], name="night"))
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index = pd.to_datetime(df.index)
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", name="night")
    return df.reindex(full).reindex(columns=ALL_METRICS).astype(float)
