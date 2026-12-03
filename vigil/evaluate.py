"""Score detectors against simulated people whose illness dates are known.

The questions a wearable team would ask, in order:

1. Sensitivity: of the illness episodes, how many got an alert in time?
   An alert counts if it fires after the body started changing and no later
   than 2 days after symptoms began (``late_days``).
2. Lead time: how many days before symptoms did it fire?
3. False alarms: alerts outside any illness, per 100 healthy nights. People
   stop trusting (and stop wearing) a device that cries wolf, so methods are
   compared at the *same* false-alarm budget, not at their default settings.

Thresholds are chosen on a development cohort and reported on a separate test
cohort with different random seeds, so the numbers are not tuned to the test.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .detect import DetectorConfig, detect
from .simulate import Episode

Cohort = list[tuple[pd.DataFrame, list[Episode]]]


@dataclass
class Score:
    episodes: int = 0
    detected: int = 0
    early: int = 0                   # detected on or before symptom day 0
    lead_days: list[int] = field(default_factory=list)
    false_alerts: int = 0
    healthy_nights: int = 0
    by_severity: dict = field(default_factory=lambda: {"mild": [0, 0], "moderate": [0, 0]})

    @property
    def sensitivity(self) -> float:
        return self.detected / self.episodes if self.episodes else float("nan")

    @property
    def fa_per_100(self) -> float:
        return 100.0 * self.false_alerts / self.healthy_nights if self.healthy_nights else float("nan")

    def add(self, other: "Score") -> None:
        self.episodes += other.episodes
        self.detected += other.detected
        self.early += other.early
        self.lead_days += other.lead_days
        self.false_alerts += other.false_alerts
        self.healthy_nights += other.healthy_nights
        for k in self.by_severity:
            self.by_severity[k][0] += other.by_severity[k][0]
            self.by_severity[k][1] += other.by_severity[k][1]

    def row(self) -> dict:
        lead = np.array(self.lead_days) if self.lead_days else np.array([np.nan])
        mod = self.by_severity["moderate"]
        mild = self.by_severity["mild"]
        return {
            "sensitivity": round(self.sensitivity, 3),
            "caught_before_symptoms": round(self.early / self.episodes, 3) if self.episodes else np.nan,
            "median_lead_days": float(np.median(lead)) if self.lead_days else float("nan"),
            "false_alarms_per_100_nights": round(self.fa_per_100, 2),
            "false_alarms_per_year": round(self.fa_per_100 * 3.65, 1),
            "sens_moderate": round(mod[1] / mod[0], 3) if mod[0] else np.nan,
            "sens_mild": round(mild[1] / mild[0], 3) if mild[0] else np.nan,
            "episodes": self.episodes,
        }


def score_person(
    alert_nights: Iterable[pd.Timestamp],
    judged_nights: pd.DatetimeIndex,
    episodes: list[Episode],
    late_days: int = 2,
    recovery_days: int = 7,
) -> Score:
    alerts = sorted(pd.Timestamp(a) for a in alert_nights)
    s = Score(episodes=len(episodes))
    sick = pd.DatetimeIndex([])
    used: set[pd.Timestamp] = set()
    for ep in episodes:
        lo = ep.physio_start
        hi = ep.onset + pd.Timedelta(days=late_days)
        hits = [a for a in alerts if lo <= a <= hi]
        s.by_severity[ep.severity][0] += 1
        if hits:
            first = hits[0]
            lead = (ep.onset - first).days
            s.detected += 1
            s.lead_days.append(lead)
            s.early += int(lead >= 0)
            s.by_severity[ep.severity][1] += 1
        # The whole illness plus recovery is neither "healthy" nor a false alarm.
        span = pd.date_range(lo, ep.end + pd.Timedelta(days=recovery_days), freq="D")
        sick = sick.union(span)
        used.update(a for a in alerts if a in span)
    s.false_alerts = sum(1 for a in alerts if a not in used)
    s.healthy_nights = int((~judged_nights.isin(sick)).sum())
    return s


# --- Methods -----------------------------------------------------------------
# Each method maps a sensitivity knob to a DetectorConfig. Lower knob values are
# more sensitive. Every method uses the same personal-baseline machinery, so the
# comparison isolates the decision rule.

def _rhr_only(z: float) -> DetectorConfig:
    return DetectorConfig(metrics=["resting_hr"], min_metrics=1, z_threshold=z,
                          use_trend=False, use_guard=False)


def _two_of_n(z: float) -> DetectorConfig:
    return DetectorConfig(min_metrics=2, z_threshold=z, use_trend=False, use_guard=False)


def _vigil(h: float) -> DetectorConfig:
    return DetectorConfig(cusum_h=h)


Z_GRID = [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0]
H_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]

METHODS: dict[str, tuple[Callable[[float], DetectorConfig], list[float]]] = {
    "Resting HR only": (_rhr_only, Z_GRID),
    "2-of-5 metrics, same night": (_two_of_n, Z_GRID),
    "Vigil": (_vigil, H_GRID),
}

# Ablations: switch off one Vigil idea at a time (each tuned to the same budget).
ABLATIONS: dict[str, tuple[Callable[[float], DetectorConfig], list[float]]] = {
    "Vigil, full": (_vigil, H_GRID),
    "without the trend rule": (lambda z: replace(_vigil(99.0), use_trend=False, z_threshold=z), Z_GRID),
    "without two-metric agreement": (lambda h: replace(_vigil(h), min_metrics=1, z_threshold=h + 1.0),
                                     H_GRID + [10.0, 12.0, 15.0, 20.0, 25.0]),
    "with the baseline guard on": (lambda h: replace(_vigil(h), use_guard=True), H_GRID),
    "with mean/SD baselines": (lambda h: replace(_vigil(h), robust=False), H_GRID),
}


def run_people(cohort: Cohort, cfg: DetectorConfig) -> list[Score]:
    out = []
    for df, eps in cohort:
        res = detect(df, cfg)
        judged = res.nights.index[np.isfinite(res.nights["signal"].to_numpy())]
        out.append(score_person([a.night for a in res.alerts], judged, eps))
    return out


def run(cohort: Cohort, cfg: DetectorConfig) -> Score:
    total = Score()
    for s in run_people(cohort, cfg):
        total.add(s)
    return total


def bootstrap_ci(detected: np.ndarray, episodes: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for pooled sensitivity, resampling people (not episodes)."""
    rng = np.random.default_rng(seed)
    n = len(detected)
    idx = rng.integers(0, n, size=(reps, n))
    sens = detected[idx].sum(1) / np.maximum(1, episodes[idx].sum(1))
    lo, hi = np.percentile(sens, [2.5, 97.5])
    return float(lo), float(hi)


def paired_diff_ci(det_a: np.ndarray, det_b: np.ndarray, episodes: np.ndarray,
                   reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Sensitivity of A minus B on the same people, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    n = len(episodes)
    idx = rng.integers(0, n, size=(reps, n))
    tot = np.maximum(1, episodes[idx].sum(1))
    d = (det_a[idx].sum(1) - det_b[idx].sum(1)) / tot
    point = (det_a.sum() - det_b.sum()) / max(1, episodes.sum())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def operating_curve(cohort: Cohort, make: Callable[[float], DetectorConfig], knobs: list[float]) -> pd.DataFrame:
    rows = []
    for k in knobs:
        sc = run(cohort, make(k))
        rows.append({"knob": k, **sc.row()})
    return pd.DataFrame(rows)


def pick_knob(curve: pd.DataFrame, budget_per_100: float) -> float:
    """Most sensitive setting whose false-alarm rate fits the budget."""
    ok = curve[curve["false_alarms_per_100_nights"] <= budget_per_100]
    if ok.empty:
        return float(curve.sort_values("false_alarms_per_100_nights")["knob"].iloc[0])
    return float(ok.sort_values(["sensitivity", "false_alarms_per_100_nights"], ascending=[False, True])["knob"].iloc[0])


def compare(dev: Cohort, test: Cohort, budget_per_100: float = 1.0,
            methods: dict | None = None):
    """Tune each method on ``dev`` to the budget, then score it on ``test``.

    Returns the test-set table, each method's dev operating curve, and the
    per-person detected counts on the test cohort (for paired comparisons).
    """
    methods = methods or METHODS
    rows, curves, per_person = [], {}, {}
    for name, (make, knobs) in methods.items():
        curve = operating_curve(dev, make, knobs)
        curves[name] = curve
        k = pick_knob(curve, budget_per_100)
        people = run_people(test, make(k))
        total = Score()
        for p in people:
            total.add(p)
        det = np.array([p.detected for p in people])
        eps = np.array([p.episodes for p in people])
        lo, hi = bootstrap_ci(det, eps)
        rows.append({"method": name, "setting": k, **total.row(),
                     "sens_ci_low": round(lo, 3), "sens_ci_high": round(hi, 3),
                     "met_budget": bool(total.fa_per_100 <= budget_per_100 * 1.25)})
        per_person[name] = (det, eps)
    return pd.DataFrame(rows), curves, per_person
