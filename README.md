# Vigil

**Early warning from your own wearable data.** Vigil reads an Apple Health export or Oura Ring data, learns what normal looks like for *you*, and flags the nights when two or more signals drift away from it together (resting heart rate, HRV, respiratory rate, skin temperature, blood oxygen). Each alert says why in plain language:

> *Over the last 3 nights: Respiratory rate averaged 12.0 br/min vs your usual 11.2; Skin temperature averaged +0.22 °C vs your usual.*

Wearable studies have shown that these signals often shift a day or more before people feel sick (Mishra et al., *Nature Biomedical Engineering* 2020; Smarr et al., *Scientific Reports* 2020). Apple's Vitals app and Oura's readiness features use the same raw signals. Vigil is an open, measured take on the question underneath them: **how do you catch more real illness without crying wolf?**

![A Vigil report: alerts with reasons, and close-ups of the signals behind each one](docs/report.png)

*A report for a simulated person. Each alert says which signals moved, in that person's own units; the close-ups show three weeks before and ten days after.*

## Results

Simulated test cohort: 200 people × 365 nights, 435 illness episodes. Each method was tuned on a separate cohort to the same false-alarm budget (1 per 100 healthy nights, about 3.5 a year), then scored once on the test cohort. An alert counts as a catch if it fires after the body starts changing and no later than 2 days after symptoms begin.

| Method | Illnesses caught (95% CI) | Caught before symptoms | Mild illnesses caught | False alarms / year |
|---|---|---|---|---|
| Resting heart rate only | 40.0% (35.2–44.8) | 23.4% | 16.5% | 3.7 |
| Two or more metrics off, same night | 73.6% (69.6–77.3) | **52.6%** | 39.2% | 3.5 |
| **Vigil** | **79.1%** (75.2–82.9) | 49.2% | **49.4%** | **3.1** |

Vigil catches 5.5 percentage points more illnesses than the same-night rule (paired bootstrap 95% CI +2.3 to +8.9) with fewer false alarms. Most of the gain is in mild illnesses. The trade-off: a same-night rule fires a little earlier when it fires at all, so slightly more of its catches land before symptoms.

![Operating curves](results/operating_curves.svg)

*Illnesses caught versus false alarms per 100 healthy nights, on the tuning cohort (100 simulated people). Every method uses the same personal baselines; only the decision rule differs.*

### What each idea is worth (ablations, same budget)

| Change to Vigil | Caught | Δ vs Vigil (95% CI) | What it shows |
|---|---|---|---|
| Remove the trend rule | 73.6% | −5.5 (−8.9 to −2.3) | Accumulating several mildly-off nights is what catches mild illness. |
| Remove two-metric agreement (use the single worst metric) | 22.1% | −57.0 | Cannot even get down to the budget (1.28 false alarms per 100 nights). One noisy metric is the main source of false alarms. |
| Turn the baseline guard on | 72.4% | −6.7 (−9.8 to −3.7) | **A feature I expected to help made things worse.** See below. |
| Mean/SD baselines instead of median/MAD | 80.5% | +1.4 (−1.5 to +4.1) | No measurable difference on this simulator. |

**The guard that backfired.** The obvious worry is that a week of illness becomes your "new normal", so I added a guard that leaves the nights around each alert out of future baselines. The ablation showed it costs 6.7 points. A 30-night median already shrugs off a week of illness, and dropping the nights around *false* alarms (which are nights that looked bad) biases the baseline toward your best nights, so more ordinary nights look abnormal. It is now off by default, kept as an option, and the finding is documented in `vigil/detect.py`.

**Median vs mean.** I kept median/MAD baselines, but this evaluation does not show they help: the simulator has no sensor glitches (a loose band, a hot bath before bed), which is exactly where robust statistics should matter. Adding glitches is the next experiment, and I'd want to see the result before claiming it.

## How it works

```mermaid
flowchart LR
    A[Apple Health export<br/>or Oura API] --> B[One row per night]
    B --> C[Personal baseline<br/>median of last 30 nights]
    C --> D[How far off tonight is<br/>in the worrying direction]
    D --> E[Agreement signal<br/>2nd-highest of 5 metrics]
    E --> F{Two metrics way off<br/>tonight?}
    E --> G[CUSUM: several mildly<br/>off nights add up]
    F -->|yes| H[Alert + reason]
    G -->|crosses 3.0| H
```

1. **Personal baseline.** For each metric, the median and spread (MAD × 1.4826) of your last 30 usable nights. Needs 14 nights before it judges anything.
2. **Adverse z-score.** How far tonight is from your baseline, in units of your own spread, counting only the worrying direction (heart rate up, HRV down, temperature up, ...).
3. **Agreement signal.** The *second-highest* adverse z-score of the night, so it is high only when at least two independent sensors agree. "Signal ≥ 2" is the familiar "two or more metrics out of range" rule.
4. **Two alerts.** *Trend*: a CUSUM over the agreement signal (each night adds at most 2.5, minus a 0.7 allowance; alert at 3.0), so several mildly-off nights add up while one rough night cannot trigger it alone. *Same night*: two metrics both 3+ spreads off.
5. **Explanation.** The metrics that moved, in your units, averaged over the nights the evidence built.

The simulator (`vigil/simulate.py`) gives each person their own set points, seasonal drift, autocorrelated noise, weekend sleep, missing data (SpO2 missing on about a third of nights), "rough nights" (late nights, alcohol, hard training) that mimic illness for a night or two, and illness episodes that start 0–3 days before symptoms. Every assumption is written down in that file.

## Run it

```bash
pip install -e .            # Python 3.10+, numpy, pandas
vigil demo                  # simulate a person, write an Apple Health export, parse it, detect, report
vigil evaluate              # reproduce the tables above (10–15 minutes on 2 cores)
python -m pytest            # 17 tests
```

**On your own Apple Watch data:** iPhone Health app → your profile picture → *Export All Health Data*. Unzip and run:

```bash
vigil analyze apple_health_export/export.xml --out my_report.html
vigil analyze apple_health_export/export.xml --calibrate 1.0   # tune to ≤1 alert per 100 nights on your history
```

The export is streamed, so multi-gigabyte files are fine. Nights run noon to noon and are keyed by the date you woke up; HRV, respiratory rate and SpO2 only count overnight samples.

**On Oura data:** save the JSON from the `/v2/usercollection/sleep` and `/daily_readiness` endpoints and run `vigil analyze sleep.json --readiness readiness.json`, or call `vigil.ingest.oura.fetch_oura(token, start, end)` with an OAuth2 token (Oura retired personal access tokens in December 2025). **Any CSV** with a `night` column and metric columns also works.

Open [`examples/demo_report.html`](examples/demo_report.html) for the full sample report. The demo person (seed 6) was picked because they show both alert types and a false alarm; the tables above are the numbers to judge it by.

## Limitations

- **Simulated data only.** The numbers measure the method against stated assumptions, not against real people. The real test needs nights from people with confirmed illness onset dates (for example, a study cohort or an IRB-approved app study).
- **The illness model favours persistence.** Vigil's trend rule wins because simulated illness lasts several nights while confounders last one or two. If real illness signals were as brief as a bad night's sleep, the advantage would shrink.
- **Menstrual cycles are not modelled.** Skin temperature rises in the luteal phase; a real product needs cycle-aware baselines or it will alert on a normal cycle.
- **Device and routine changes** (new watch, new time zone) shift baselines and will produce alerts until the baseline catches up.
- **Not a medical device.** An alert means "unlike your usual", not "you are sick". Nothing here diagnoses anything.

## Layout

```
vigil/metrics.py        metrics, which direction is adverse, minimum spreads
vigil/detect.py         baselines, agreement signal, CUSUM, alerts, calibration
vigil/ingest/           Apple Health export.xml, Oura API v2, generic CSV
vigil/simulate.py       synthetic people with known illness dates; Apple export writer
vigil/evaluate.py       scoring, operating curves, tuning on dev / scoring on test, bootstrap CIs
vigil/report.py         self-contained HTML report (inline SVG)
vigil/cli.py            analyze / demo / evaluate
results/                evaluation.json, operating_curves.svg
WALKTHROUGH.md          design decisions and questions to expect
```

MIT licensed.
