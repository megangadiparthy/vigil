"""Self-contained HTML report (inline SVG, no JavaScript, no external files)."""

from __future__ import annotations

import html
from datetime import date

import numpy as np
import pandas as pd

from .detect import DetectionResult
from .metrics import METRICS

W, H = 760, 120          # chart size in px
PAD_L, PAD_R, PAD_T, PAD_B = 52, 12, 10, 22

CSS = """
:root { --bg:#fbfaf7; --fg:#1d1d1f; --muted:#6b6b70; --line:#2f6fdf; --band:#2f6fdf22;
        --alert:#d4462f; --sick:#f2b70533; --grid:#e6e4de; --card:#ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#141416; --fg:#ececef; --muted:#9a9aa2; --line:#7aa7ff; --band:#7aa7ff26;
  --alert:#ff7a63; --sick:#f2b70526; --grid:#2a2a2e; --card:#1c1c1f; } }
:root[data-theme="dark"] { --bg:#141416; --fg:#ececef; --muted:#9a9aa2; --line:#7aa7ff;
  --band:#7aa7ff26; --alert:#ff7a63; --sick:#f2b70526; --grid:#2a2a2e; --card:#1c1c1f; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 820px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 28px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 32px 0 8px; }
.sub { color: var(--muted); margin: 0 0 20px; }
.note { background: var(--card); border: 1px solid var(--grid); border-radius: 10px;
        padding: 12px 14px; color: var(--muted); font-size: 13.5px; }
.stats { display:flex; gap: 10px; flex-wrap: wrap; margin: 16px 0; }
.stat { background: var(--card); border:1px solid var(--grid); border-radius:10px; padding:10px 14px; min-width: 130px; }
.stat b { display:block; font-size: 22px; }
.stat span { color: var(--muted); font-size: 13px; }
table { width:100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align:left; padding: 8px 6px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 12.5px; text-transform: uppercase; letter-spacing: .04em; }
.kind { white-space: nowrap; color: var(--alert); font-weight: 600; }
td.d { white-space: nowrap; }
.close { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.close .chart { margin: 0; }
h4 { font-size: 14px; margin: 18px 0 6px; }
@media (max-width: 640px) { .close { grid-template-columns: 1fr; } }
.chart { background: var(--card); border:1px solid var(--grid); border-radius: 10px; padding: 8px 8px 2px; margin: 8px 0; }
.chart h3 { font-size: 13.5px; margin: 2px 6px 0; font-weight: 600; }
.chart h3 small { color: var(--muted); font-weight: 400; }
svg { width: 100%; height: auto; display:block; }
svg text { fill: var(--muted); font-size: 11px; }
.legend { color: var(--muted); font-size: 13px; display:flex; gap:16px; flex-wrap:wrap; margin: 8px 0; }
.sw { display:inline-block; width: 18px; height: 10px; vertical-align: middle; margin-right: 6px; border-radius: 2px; }
@media (max-width: 520px) { .stat { min-width: 0; flex: 1 1 40%; } }
"""


def _x(i: int, n: int, w: int = W) -> float:
    return PAD_L + (w - PAD_L - PAD_R) * (i / max(1, n - 1))


def _path(xs: list[float], ys: list[float | None]) -> str:
    d, pen = [], False
    for x, y in zip(xs, ys):
        if y is None or not np.isfinite(y):
            pen = False
            continue
        d.append(("L" if pen else "M") + f"{x:.1f},{y:.1f}")
        pen = True
    return " ".join(d)


def _week_ticks(index: pd.DatetimeIndex) -> list[tuple[int, str]]:
    return [(i, f"{d:%b} {d.day}") for i, d in enumerate(index) if i % 7 == 0]


def _month_ticks(index: pd.DatetimeIndex) -> list[tuple[int, str]]:
    if len(index) <= 60:
        return _week_ticks(index)
    ticks = []
    for i, d in enumerate(index):
        if d.day == 1:
            ticks.append((i, d.strftime("%b")))
    if len(ticks) > 8:
        ticks = ticks[::2]
    return ticks


def _chart(index, values, center=None, spread=None, alerts=(), sick=(), title="", unit="",
           decimals=1, y_label_fn=None, color="var(--line)", band_sigma=2.0,
           w: int = W, h: int = H, y_max: float | None = None) -> str:
    W, H = w, h  # noqa: N806 (local size for this chart)
    n = len(index)
    v = np.asarray(values, dtype=float)
    lo_vals = [v]
    hi_vals = [v]
    if center is not None:
        c = np.asarray(center, dtype=float)
        s = np.asarray(spread, dtype=float)
        lo_vals.append(c - band_sigma * s)
        hi_vals.append(c + band_sigma * s)
    lo = np.nanmin(np.concatenate(lo_vals)) if np.isfinite(np.concatenate(lo_vals)).any() else 0.0
    hi = np.nanmax(np.concatenate(hi_vals)) if np.isfinite(np.concatenate(hi_vals)).any() else 1.0
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    if y_max is not None:
        hi = min(hi, y_max)
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    def y(val):
        frac = min(1.0, max(0.0, (val - lo) / (hi - lo)))
        return PAD_T + (H - PAD_T - PAD_B) * (1 - frac)

    xs = [_x(i, n, W) for i in range(n)]
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    # illness shading (simulated truth, only in demo/evaluation reports)
    for a, b in sick:
        x0, x1 = _x(a, n, W), _x(b, n, W)
        parts.append(f'<rect x="{x0:.1f}" y="{PAD_T}" width="{max(2, x1 - x0):.1f}" '
                     f'height="{H - PAD_T - PAD_B}" fill="var(--sick)"/>')
    # gridlines + y labels
    for frac in (0.0, 0.5, 1.0):
        val = lo + pad + (hi - lo - 2 * pad) * frac
        yy = y(val)
        parts.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--grid)"/>')
        label = y_label_fn(val) if y_label_fn else f"{val:.{decimals}f}"
        parts.append(f'<text x="{PAD_L - 6}" y="{yy + 4:.1f}" text-anchor="end">{html.escape(label)}</text>')
    for i, lab in _month_ticks(index):
        parts.append(f'<text x="{_x(i, n, W):.1f}" y="{H - 6}" text-anchor="middle">{lab}</text>')
    # baseline band
    if center is not None:
        upper = [y(cc + band_sigma * ss) if np.isfinite(cc) else None for cc, ss in zip(c, s)]
        lower = [y(cc - band_sigma * ss) if np.isfinite(cc) else None for cc, ss in zip(c, s)]
        segs, cur = [], []
        for i in range(n):
            if upper[i] is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(i)
        if cur:
            segs.append(cur)
        for seg in segs:
            top = " ".join(f"{xs[i]:.1f},{upper[i]:.1f}" for i in seg)
            bot = " ".join(f"{xs[i]:.1f},{lower[i]:.1f}" for i in reversed(seg))
            parts.append(f'<polygon points="{top} {bot}" fill="var(--band)"/>')
        parts.append(f'<path d="{_path(xs, [y(cc) if np.isfinite(cc) else None for cc in c])}" '
                     f'fill="none" stroke="var(--line)" stroke-opacity=".45" stroke-dasharray="3 3"/>')
    # values
    parts.append(f'<path d="{_path(xs, [y(val) if np.isfinite(val) else None for val in v])}" '
                 f'fill="none" stroke="{color}" stroke-width="1.4"/>')
    for i in alerts:
        parts.append(f'<line x1="{xs[i]:.1f}" x2="{xs[i]:.1f}" y1="{PAD_T}" y2="{H - PAD_B}" '
                     f'stroke="var(--alert)" stroke-width="1.5"/>')
    parts.append("</svg>")
    unit_s = f" <small>{html.escape(unit)}</small>" if unit else ""
    return f'<div class="chart"><h3>{html.escape(title)}{unit_s}</h3>{"".join(parts)}</div>'


def render_report(result: DetectionResult, title: str = "Vigil report",
                  truth: list | None = None, source: str = "") -> str:
    """HTML for one person's nights. ``truth`` = simulated episodes, if known."""
    nd = result.nights
    idx = nd.index
    n = len(idx)
    pos = {d: i for i, d in enumerate(idx)}
    alert_pos = [pos[a.night] for a in result.alerts if a.night in pos]
    sick = []
    for ep in truth or []:
        a = max(0, (ep.physio_start - idx[0]).days)
        b = min(n - 1, (ep.end - idx[0]).days)
        if a < n and b >= 0:
            sick.append((a, b))

    judged = int(np.isfinite(nd["signal"]).sum())
    with_data = int(nd[[m for m in result.config.metrics if m in nd]].notna().any(axis=1).sum())
    period = f"{idx[0]:%b %-d, %Y} – {idx[-1]:%b %-d, %Y}" if n else "no data"

    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='sub'>{period}{' · ' + html.escape(source) if source else ''}</p>",
        "<div class='note'>Vigil compares each night with your own recent nights. An alert means "
        "your readings look unlike your usual, which can come from illness, but also from travel, "
        "alcohol, hard training or a new device. It is not a diagnosis and not a medical device.</div>",
        "<div class='stats'>",
        f"<div class='stat'><b>{with_data}</b><span>nights with data</span></div>",
        f"<div class='stat'><b>{judged}</b><span>nights judged</span></div>",
        f"<div class='stat'><b>{len(result.alerts)}</b><span>alerts</span></div>",
    ]
    if truth is not None:
        out.append(f"<div class='stat'><b>{len(truth)}</b><span>simulated illnesses</span></div>")
    out.append("</div>")

    out.append("<h2>Alerts</h2>")
    if result.alerts:
        out.append("<table><tr><th>Night</th><th>Type</th><th>What changed</th></tr>")
        for a in result.alerts:
            kind = "Trend" if a.kind == "trend" else "Same night"
            out.append(f"<tr><td class='d'>{a.night:%a %b %-d}</td><td class='kind'>{kind}</td>"
                       f"<td>{html.escape(a.summary)}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='sub'>No alerts in this period.</p>")

    if result.alerts:
        out.append("<h2>Alert close-ups</h2><p class='sub'>Three weeks before and ten days after each alert, "
                   "for the two metrics that moved most.</p>")
        for a in result.alerts[:8]:
            i = pos[a.night]
            lo, hi = max(0, i - 21), min(n, i + 11)
            sub = idx[lo:hi]
            sub_sick = [(max(0, s0 - lo), min(hi - lo - 1, s1 - lo)) for s0, s1 in sick if s1 >= lo and s0 < hi]
            kind = "Trend" if a.kind == "trend" else "Same night"
            out.append(f"<h4>{a.night:%a %b %-d} · {kind}</h4><div class='close'>")
            for d in a.drivers[:2]:
                m = d["metric"]
                meta = METRICS[m]
                out.append(_chart(sub, nd[m].to_numpy(dtype=float)[lo:hi],
                                  nd[f"{m}_center"].to_numpy(dtype=float)[lo:hi],
                                  nd[f"{m}_spread"].to_numpy(dtype=float)[lo:hi],
                                  [i - lo], sub_sick, meta.label, meta.unit, meta.decimals,
                                  w=380, h=130, y_max=100.0 if m == "spo2" else None))
            out.append("</div>")

    out.append("<h2>Your nights</h2>")
    out.append("<div class='legend'><span><i class='sw' style='background:var(--line)'></i>nightly value</span>"
               "<span><i class='sw' style='background:var(--band)'></i>your usual range (baseline ± 2 spreads)</span>"
               "<span><i class='sw' style='background:var(--alert)'></i>alert</span>"
               + ("<span><i class='sw' style='background:var(--sick)'></i>simulated illness</span>" if truth is not None else "")
               + "</div>")
    for m in [*result.config.metrics, "sleep_hours"]:
        if m not in nd or nd[m].notna().sum() == 0:
            continue
        meta = METRICS[m]
        has_base = f"{m}_center" in nd
        out.append(_chart(idx, nd[m].to_numpy(dtype=float),
                          nd[f"{m}_center"].to_numpy(dtype=float) if has_base else None,
                          nd[f"{m}_spread"].to_numpy(dtype=float) if has_base else None,
                          alert_pos, sick, meta.label, meta.unit, meta.decimals,
                          y_max=100.0 if m == "spo2" else None))
    out.append(_chart(idx, nd["cusum"].to_numpy(dtype=float), alerts=alert_pos, sick=sick,
                      title="Trend evidence (CUSUM)", unit=f"alerts at {result.config.cusum_h:g}",
                      decimals=1, color="var(--alert)"))
    cfg = result.config
    out.append("<h2>Settings</h2><p class='sub'>"
               f"Baseline: median of your last {cfg.window} usable nights (needs {cfg.min_history}). "
               f"Trend alert when the CUSUM of the two-metric agreement signal reaches {cfg.cusum_h:g} "
               f"(drift {cfg.drift:g}, at most {cfg.night_cap:g} per night). Same-night alert when two "
               f"metrics are both {cfg.z_threshold:g}+ spreads off. One alert per {cfg.cooldown_days} days.</p>")
    out.append(f"<p class='sub'>Generated {date.today():%b %-d, %Y} by Vigil.</p></main></body></html>")
    return "\n".join(out)


def operating_curve_svg(curves: dict[str, pd.DataFrame], budgets: tuple[float, ...] = (1.0,),
                        width: int = 640, height: int = 380) -> str:
    """Sensitivity vs false alarms per 100 healthy nights, one line per method."""
    pl, pr, pt, pb = 56, 16, 16, 44
    colors = ["#9a9aa2", "#e0a100", "#2f6fdf", "#d4462f", "#2e9d6a", "#8b5cf6", "#c2410c"]
    xmax = 4.0

    def X(v): return pl + (width - pl - pr) * min(v, xmax) / xmax
    def Y(v): return pt + (height - pt - pb) * (1 - v)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
         f'font-family="-apple-system,Segoe UI,Roboto,sans-serif" font-size="12">',
         f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    for v in (0, .25, .5, .75, 1):
        s.append(f'<line x1="{pl}" x2="{width - pr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#ebe9e3"/>')
        s.append(f'<text x="{pl - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#6b6b70">{int(v * 100)}%</text>')
    for v in range(0, int(xmax) + 1):
        s.append(f'<text x="{X(v):.1f}" y="{height - pb + 18}" text-anchor="middle" fill="#6b6b70">{v}</text>')
    for b in budgets:
        s.append(f'<line x1="{X(b):.1f}" x2="{X(b):.1f}" y1="{pt}" y2="{height - pb}" stroke="#6b6b70" stroke-dasharray="4 4"/>')
        s.append(f'<text x="{X(b) + 4:.1f}" y="{pt + 12}" fill="#6b6b70">budget</text>')
    s.append(f'<text x="{(pl + width - pr) / 2:.0f}" y="{height - 8}" text-anchor="middle" fill="#1d1d1f">'
             f'False alarms per 100 healthy nights</text>')
    s.append(f'<text transform="translate(16 {(pt + height - pb) / 2:.0f}) rotate(-90)" text-anchor="middle" '
             f'fill="#1d1d1f">Illnesses caught</text>')
    for k, (name, df) in enumerate(curves.items()):
        d = df.sort_values("false_alarms_per_100_nights")
        pts = [(X(f), Y(se)) for f, se in zip(d["false_alarms_per_100_nights"], d["sensitivity"]) if f <= xmax * 1.05]
        col = colors[k % len(colors)]
        if pts:
            s.append('<polyline fill="none" stroke="{}" stroke-width="2.2" points="{}"/>'.format(
                col, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
            for x, y in pts:
                s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{col}"/>')
        ly = height - pb - 14 - 18 * (len(curves) - 1 - k)
        s.append(f'<rect x="{width - pr - 210}" y="{ly - 9}" width="14" height="4" fill="{col}"/>')
        s.append(f'<text x="{width - pr - 190}" y="{ly - 3}" fill="#1d1d1f">{html.escape(name)}</text>')
    s.append("</svg>")
    return "\n".join(s)
