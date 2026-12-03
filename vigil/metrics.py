"""Nightly metrics Vigil understands, and which direction counts as "adverse".

Every source (Apple Health, Oura, CSV) is converted to one row per night with
these column names. A night is keyed by the date you woke up.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    # +1: higher than your baseline is adverse (e.g. resting heart rate).
    # -1: lower than your baseline is adverse (e.g. HRV).
    adverse_direction: int
    # Smallest spread we trust for a personal baseline. Stops a very stable
    # metric from turning tiny wiggles into huge z-scores.
    min_spread: float
    # Whether the metric counts toward the illness/strain score.
    in_score: bool = True
    decimals: int = 1


METRICS: dict[str, Metric] = {
    m.key: m
    for m in [
        Metric("resting_hr", "Resting heart rate", "bpm", +1, 1.0, decimals=0),
        Metric("hrv", "Heart rate variability", "ms", -1, 3.0, decimals=0),
        Metric("resp_rate", "Respiratory rate", "br/min", +1, 0.3),
        Metric("temp", "Skin temperature", "°C", +1, 0.10, decimals=2),
        # SpO2 is reported in whole percent, so a spread under 1 point is not meaningful.
        Metric("spo2", "Blood oxygen", "%", -1, 1.0, decimals=0),
        # Sleep duration is shown for context but is not part of the score:
        # short sleep has too many non-illness causes.
        Metric("sleep_hours", "Sleep", "h", -1, 0.4, in_score=False),
    ]
}

SCORE_METRICS = [k for k, m in METRICS.items() if m.in_score]
ALL_METRICS = list(METRICS)
