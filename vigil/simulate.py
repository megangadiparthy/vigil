"""Synthetic wearable data with known illness episodes, for testing detectors.

Real labelled data (nights + confirmed illness onset dates) is rare and private,
so the evaluation uses a simulator whose assumptions are written down here and
can be argued with. The shape of an episode follows what wearable studies have
reported: resting heart rate and skin temperature rise, and HRV falls, often a
day or more *before* symptoms (e.g. Mishra et al., Nature Biomedical
Engineering 2020; Smarr et al., Scientific Reports 2020). The magnitudes below
are assumptions, not measurements.

Healthy life is noisy too: late nights, alcohol and hard training produce
one-night swings in the same metrics. Those confounders are what make false
alarms, so they are simulated on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import ALL_METRICS


@dataclass
class Episode:
    onset: pd.Timestamp       # first day with symptoms (day 0)
    lead_days: int            # physiology starts changing this many days before onset
    full_days: int            # days at full effect
    severity: str             # "mild" or "moderate"
    effects: dict             # full-effect change per metric

    @property
    def physio_start(self) -> pd.Timestamp:
        return self.onset - pd.Timedelta(days=self.lead_days)

    @property
    def end(self) -> pd.Timestamp:
        return self.physio_start + pd.Timedelta(days=self.full_days + 4)


@dataclass
class SimConfig:
    nights: int = 365
    start: str = "2025-01-01"
    episodes_per_year: float = 3.0
    confounder_rate: float = 0.07      # chance of a late night / drinks / hard session
    missing_metric_rate: float = 0.05  # one metric missing on a night
    missing_night_rate: float = 0.04   # watch not worn
    spo2_missing_rate: float = 0.30    # many devices only sometimes report SpO2


def _ar1(rng: np.random.Generator, n: int, sd: float, phi: float = 0.35) -> np.ndarray:
    e = rng.normal(0.0, sd * np.sqrt(1 - phi**2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _episode_profile(day_from_start: int, full_days: int) -> float:
    """0 before the start, ramps up over two days, holds, fades over three."""
    if day_from_start < 0:
        return 0.0
    if day_from_start == 0:
        return 0.5
    if day_from_start == 1:
        return 0.85
    if day_from_start <= full_days:
        return 1.0
    fade = day_from_start - full_days
    return max(0.0, 1.0 - fade / 3.0)


def simulate_person(seed: int, cfg: SimConfig | None = None) -> tuple[pd.DataFrame, list[Episode]]:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed)
    n = cfg.nights
    nights = pd.date_range(cfg.start, periods=n, freq="D", name="night")

    # Personal set points differ a lot between people; that is why baselines are personal.
    rhr0 = float(np.clip(rng.normal(58, 7), 42, 80))
    hrv0 = float(np.clip(np.exp(rng.normal(np.log(45), 0.35)), 15, 140))
    rr0 = float(rng.normal(14.5, 1.3))
    temp0 = float(rng.normal(35.3, 0.4))      # wrist temperature, °C
    spo2_0 = float(np.clip(rng.normal(96.5, 0.9), 93.5, 99.3))
    sleep0 = float(np.clip(rng.normal(7.1, 0.6), 5.5, 8.8))

    t = np.arange(n)
    season = np.sin(2 * np.pi * (t + rng.integers(0, 365)) / 365.0)
    weekend = np.asarray(nights.dayofweek.isin([5, 6]))

    rhr = rhr0 + 1.2 * season + _ar1(rng, n, 2.0)
    log_hrv = np.log(hrv0) - 0.04 * season + _ar1(rng, n, 0.14)
    rr = rr0 + _ar1(rng, n, 0.35)
    temp = temp0 + 0.08 * season + _ar1(rng, n, 0.12)
    spo2 = spo2_0 + _ar1(rng, n, 0.7)
    sleep = sleep0 + 0.4 * weekend + _ar1(rng, n, 0.7, phi=0.2)

    # Confounders: one rough night (occasionally two in a row).
    rough = rng.random(n) < cfg.confounder_rate
    rough |= np.roll(rough, 1) & (rng.random(n) < 0.25)
    k = int(rough.sum())
    rhr[rough] += rng.uniform(2, 6, k)
    log_hrv[rough] -= rng.uniform(0.10, 0.30, k)
    temp[rough] += rng.uniform(0.05, 0.25, k)
    rr[rough] += rng.uniform(0.0, 0.4, k)
    sleep[rough] -= rng.uniform(0.5, 2.0, k)

    # Illness episodes, at least 30 days apart, none in the first 45 nights
    # (detectors need history before they can judge anything).
    episodes: list[Episode] = []
    day = 45
    rate = cfg.episodes_per_year / 365.0
    while True:
        day += int(rng.geometric(rate))
        if day >= n - 10:
            break
        moderate = rng.random() < 0.6
        lead = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.30, 0.30, 0.15]))
        full = int(rng.integers(3, 8))
        if moderate:
            fx = {
                "resting_hr": rng.uniform(4, 9),
                "hrv": -rng.uniform(0.20, 0.40),       # fraction
                "resp_rate": rng.uniform(0.6, 1.6),
                "temp": rng.uniform(0.30, 0.90),
                "spo2": -rng.uniform(0.3, 1.5),
            }
        else:
            fx = {
                "resting_hr": rng.uniform(2, 4.5),
                "hrv": -rng.uniform(0.08, 0.20),
                "resp_rate": rng.uniform(0.2, 0.7),
                "temp": rng.uniform(0.10, 0.35),
                "spo2": -rng.uniform(0.0, 0.5),
            }
        ep = Episode(onset=nights[day], lead_days=lead, full_days=full,
                     severity="moderate" if moderate else "mild", effects=fx)
        episodes.append(ep)
        start_idx = day - lead
        for j in range(start_idx, min(n, start_idx + full + 5)):
            f = _episode_profile(j - start_idx, full)
            rhr[j] += f * fx["resting_hr"]
            log_hrv[j] += np.log1p(f * fx["hrv"])
            rr[j] += f * fx["resp_rate"]
            temp[j] += f * fx["temp"]
            spo2[j] += f * fx["spo2"]
            sleep[j] += f * 0.6
        day += 30

    df = pd.DataFrame(
        {
            "resting_hr": np.round(rhr, 0),
            "hrv": np.round(np.exp(log_hrv), 0),
            "resp_rate": np.round(rr, 1),
            "temp": np.round(temp, 2),
            "spo2": np.round(np.clip(spo2, 85, 100), 0),
            "sleep_hours": np.round(np.clip(sleep, 2.0, 11.5), 2),
        },
        index=nights,
    )[ALL_METRICS]

    # Gaps: individual metrics, SpO2 more often, and whole nights off the wrist.
    mask = rng.random(df.shape) < cfg.missing_metric_rate
    df = df.mask(mask)
    df.loc[rng.random(n) < cfg.spo2_missing_rate, "spo2"] = np.nan
    df.loc[rng.random(n) < cfg.missing_night_rate, :] = np.nan
    return df, episodes


def simulate_cohort(people: int, seed: int = 0, cfg: SimConfig | None = None):
    """[(nightly_df, episodes), ...] for ``people`` simulated people."""
    return [simulate_person(seed * 100_003 + i, cfg) for i in range(people)]


def to_apple_export_xml(df: pd.DataFrame, path: str) -> None:
    """Write nights as a (small) Apple Health export.xml, to exercise the parser."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<HealthData locale="en_US">',
             ' <ExportDate value="2026-01-01 08:00:00 -0800"/>']

    def rec(rtype: str, unit: str, start: pd.Timestamp, end: pd.Timestamp, value: str) -> str:
        s = start.strftime("%Y-%m-%d %H:%M:%S -0800")
        e = end.strftime("%Y-%m-%d %H:%M:%S -0800")
        return (f' <Record type="{rtype}" sourceName="Apple Watch" unit="{unit}" '
                f'creationDate="{e}" startDate="{s}" endDate="{e}" value="{value}"/>')

    for night, row in df.iterrows():
        bed = night - pd.Timedelta(hours=1)         # 23:00 the evening before
        wake = night + pd.Timedelta(hours=7)        # 07:00 on the wake date
        if not np.isnan(row["resting_hr"]):
            lines.append(rec("HKQuantityTypeIdentifierRestingHeartRate", "count/min",
                             night, night + pd.Timedelta(hours=23, minutes=59), f"{row['resting_hr']:.0f}"))
        if not np.isnan(row["hrv"]):
            # two overnight SDNN samples plus one daytime sample the parser must ignore
            for h, v in ((2, row["hrv"]), (4, row["hrv"]), (15, row["hrv"] * 0.6)):
                ts = night + pd.Timedelta(hours=h)
                lines.append(rec("HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "ms", ts, ts, f"{v:.1f}"))
        if not np.isnan(row["resp_rate"]):
            ts = night + pd.Timedelta(hours=3)
            lines.append(rec("HKQuantityTypeIdentifierRespiratoryRate", "count/min", ts, ts, f"{row['resp_rate']:.1f}"))
        if not np.isnan(row["temp"]):
            lines.append(rec("HKQuantityTypeIdentifierAppleSleepingWristTemperature", "degC", bed, wake, f"{row['temp']:.2f}"))
        if not np.isnan(row["spo2"]):
            ts = night + pd.Timedelta(hours=3, minutes=30)
            lines.append(rec("HKQuantityTypeIdentifierOxygenSaturation", "%", ts, ts, f"{row['spo2'] / 100:.2f}"))
        if not np.isnan(row["sleep_hours"]):
            lines.append(
                f' <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Apple Watch" '
                f'startDate="{bed.strftime("%Y-%m-%d %H:%M:%S -0800")}" '
                f'endDate="{(bed + pd.Timedelta(hours=row["sleep_hours"])).strftime("%Y-%m-%d %H:%M:%S -0800")}" '
                f'value="HKCategoryValueSleepAnalysisAsleepCore"/>'
            )
    lines.append("</HealthData>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
