"""Personal-baseline detection.

For every night and metric Vigil asks: how unusual is tonight *for you*?

1. Baseline: median and spread (MAD) of your previous ``window`` nights. Robust
   statistics, so one bad night does not drag the baseline around.
2. Adverse z-score: distance from baseline in units of spread, counting only the
   direction that signals strain (resting HR up, HRV down, ...). The other
   direction counts as 0.
3. Agreement signal: the *second-highest* adverse z-score of the night. It is
   high only when at least two independent sensors agree that something is off,
   so one noisy metric (a loose watch, one glass of wine) cannot drive it.
   "Signal >= 2" is exactly the familiar "two or more metrics out of range" rule.
4. Two ways to raise an alert:
   * Trend: a CUSUM over the agreement signal. Each night adds
     ``min(signal, night_cap) - drift``; the sum never drops below 0, and an
     alert fires when it reaches ``cusum_h``. A single rough night is capped,
     so it takes several nights that are each a bit off to get there. Illness
     tends to look like that; a late night does not.
   * Same-night: signal at or above ``z_threshold``, for a jump too large to
     wait on.
5. Optional guard (off by default): after an alert, leave the build-up nights
   and the next ``guard_days`` nights out of future baselines. It sounds
   necessary, but the evaluation showed it hurts: a 30-night median already
   shrugs off a week of illness, and dropping the nights around *false* alerts
   biases the baseline toward your best nights, which causes more alerts.

Nothing here diagnoses anything. An alert means "your body is reading unlike
your usual", nothing more.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .metrics import METRICS, SCORE_METRICS


@dataclass
class DetectorConfig:
    window: int = 30            # usable nights in each baseline
    min_history: int = 14       # nights needed before a metric is judged
    z_threshold: float = 3.0    # same-night alert when two metrics are this far off
    min_metrics: int = 2        # metrics that must agree (2 = second-highest z)
    drift: float = 0.7          # CUSUM allowance per night, in z units
    night_cap: float = 2.5      # most one night can add to the CUSUM
    cusum_h: float = 3.0        # CUSUM alarm level (tuned to ~1 false alert per 100 nights)
    cooldown_days: int = 7      # one alert per episode
    guard_days: int = 10        # nights after an alert left out of baselines (if use_guard)
    use_trend: bool = True
    use_guard: bool = False     # see note 5 above
    robust: bool = True         # median/MAD (True) or mean/SD (False)
    metrics: list[str] = field(default_factory=lambda: list(SCORE_METRICS))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Alert:
    night: pd.Timestamp
    kind: str                   # "same-night" or "trend"
    signal: float               # agreement signal on the alert night
    nights_building: int        # nights the evidence built over (1 for same-night)
    drivers: list[dict]         # metrics behind the alert, strongest first

    @property
    def summary(self) -> str:
        parts = [d["text"] for d in self.drivers[:3]]
        lead = "" if self.nights_building <= 1 else f"Over the last {self.nights_building} nights: "
        return lead + ("; ".join(parts) if parts else "several small deviations")


@dataclass
class DetectionResult:
    nights: pd.DataFrame        # per-night values, baselines, z-scores, signal, flags
    alerts: list[Alert]
    config: DetectorConfig

    def alerts_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"night": a.night.date(), "kind": a.kind, "signal": round(a.signal, 2), "why": a.summary}
                for a in self.alerts
            ],
            columns=["night", "kind", "signal", "why"],
        )


def _baseline(values: np.ndarray, robust: bool) -> tuple[float, float]:
    if robust:
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        return med, 1.4826 * mad
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _describe(metric: str, value: float, center: float, averaged: bool) -> str:
    m = METRICS[metric]
    word = "averaged " if averaged else ""
    diff = value - center
    if metric == "temp":
        return f"{m.label} {word}{diff:+.2f} °C vs your usual"
    if metric == "hrv":
        pct = 100.0 * diff / center if center else 0.0
        return f"{m.label} {word}{value:.0f} ms vs your usual {center:.0f} ({pct:+.0f}%)"
    fmt = f"{{:.{m.decimals}f}}"
    return f"{m.label} {word}{fmt.format(value)} {m.unit} vs your usual {fmt.format(center)}"


def _agreement(zs: list[float], k: int) -> float:
    """k-th highest value (k=2: second-highest)."""
    if len(zs) < k:
        return 0.0
    return sorted(zs, reverse=True)[k - 1]


def detect(df: pd.DataFrame, config: DetectorConfig | None = None) -> DetectionResult:
    """Run the detector over a nightly DataFrame (index = night, columns = metrics)."""
    cfg = config or DetectorConfig()
    metrics = [m for m in cfg.metrics if m in df.columns]
    k = min(cfg.min_metrics, len(metrics))
    df = df.sort_index()
    nights = df.index
    values = {m: df[m].to_numpy(dtype=float) for m in metrics}
    n = len(df)

    usable = np.ones(n, dtype=bool)  # False = left out of future baselines
    out = {f"{m}_{key}": np.full(n, np.nan) for m in metrics for key in ("center", "spread", "z")}
    signal = np.full(n, np.nan)
    cusum = np.zeros(n)
    alert_kind = np.array([""] * n, dtype=object)
    alerts: list[Alert] = []

    c = 0.0
    run_start: int | None = None     # first night of the current CUSUM run
    last_alert: pd.Timestamp | None = None
    for i in range(n):
        # Look back up to twice the window to collect ``window`` usable nights,
        # so nights left out by the guard do not starve the baseline.
        lo = max(0, i - 2 * cfg.window)
        zs: dict[str, float] = {}
        for m in metrics:
            x = values[m][i]
            hist = values[m][lo:i][usable[lo:i]]
            hist = hist[~np.isnan(hist)][-cfg.window:]
            if len(hist) < cfg.min_history:
                continue
            center, spread = _baseline(hist, cfg.robust)
            spread = max(spread, METRICS[m].min_spread)
            out[f"{m}_center"][i], out[f"{m}_spread"][i] = center, spread
            if np.isnan(x):
                continue
            z = max(0.0, METRICS[m].adverse_direction * (x - center) / spread)
            out[f"{m}_z"][i] = z
            zs[m] = z

        if len(zs) < max(k, min(2, len(metrics))):
            cusum[i] = c             # not enough data tonight: carry the CUSUM over
            continue
        s = _agreement(list(zs.values()), k)
        signal[i] = s
        if cfg.use_trend:
            c_new = max(0.0, c + min(s, cfg.night_cap) - cfg.drift)
            if c == 0.0 and c_new > 0.0:
                run_start = i
            elif c_new == 0.0:
                run_start = None
            c = c_new
        cusum[i] = c

        kind = ""
        if s >= cfg.z_threshold:
            kind = "same-night"
        elif cfg.use_trend and c >= cfg.cusum_h:
            kind = "trend"
        if not kind:
            continue

        night = nights[i]
        if last_alert is None or (night - last_alert).days > cfg.cooldown_days:
            start = i if kind == "same-night" or run_start is None else run_start
            alerts.append(_make_alert(night, kind, s, start, i, metrics, values, out))
            alert_kind[i] = kind
            last_alert = night
            if cfg.use_guard:
                # Leave the build-up and the next guard_days nights out of baselines.
                usable[max(0, start - 1): min(n, i + cfg.guard_days + 1)] = False
        c, run_start = 0.0, None
        cusum[i] = 0.0

    nights_df = df[metrics].copy()
    for key, arr in out.items():
        nights_df[key] = arr
    nights_df["signal"] = signal
    nights_df["cusum"] = cusum
    nights_df["alert"] = alert_kind
    nights_df["in_baseline"] = usable
    return DetectionResult(nights=nights_df, alerts=alerts, config=cfg)


def _make_alert(night, kind, s, start, i, metrics, values, out) -> Alert:
    start = max(start, i - 4)        # describe at most the last 5 nights
    span = slice(start, i + 1)
    drivers = []
    for m in metrics:
        z = out[f"{m}_z"][span]
        if np.all(np.isnan(z)):
            continue
        mean_z = float(np.nanmean(z))
        if mean_z < 1.0:
            continue
        val = float(np.nanmean(values[m][span]))
        center = float(np.nanmean(out[f"{m}_center"][span]))
        drivers.append({"metric": m, "z": round(mean_z, 2),
                        "text": _describe(m, val, center, averaged=i > start)})
    drivers.sort(key=lambda d: d["z"], reverse=True)
    return Alert(night=night, kind=kind, signal=float(s), nights_building=i - start + 1, drivers=drivers)


def calibrate(
    df: pd.DataFrame,
    target_per_100_nights: float = 1.0,
    base: DetectorConfig | None = None,
    h_grid: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0),
) -> DetectorConfig:
    """Pick the most sensitive alarm level that keeps alerts under a target rate.

    Run this on a stretch of your own data from a period when you were mostly
    well. Alarm levels are tried from most to least sensitive, and the first one
    at or under the target rate wins.
    """
    base = base or DetectorConfig()
    for h in h_grid:
        cfg = DetectorConfig(**{**base.to_dict(), "cusum_h": h})
        res = detect(df, cfg)
        judged = int(np.isfinite(res.nights["signal"]).sum())
        if judged and 100.0 * len(res.alerts) / judged <= target_per_100_nights:
            return cfg
    return DetectorConfig(**{**base.to_dict(), "cusum_h": h_grid[-1]})


def episodes(alerts: list[Alert], gap_days: int = 7) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Group alerts that are close together (for reporting)."""
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for a in alerts:
        if spans and a.night - spans[-1][1] <= timedelta(days=gap_days):
            spans[-1] = (spans[-1][0], a.night)
        else:
            spans.append((a.night, a.night))
    return spans
