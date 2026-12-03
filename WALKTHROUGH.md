# Vigil walkthrough

Read this before you talk about Vigil in an interview. Every design choice below is one you should be able to defend in your own words, and the numbers are the ones in `results/evaluation.json`.

## The 30-second version

"Wearables already measure the signals that move when you're getting sick. The hard part isn't detecting change, it's detecting it without false alarms, because people stop trusting a device that cries wolf. I built Vigil to measure that trade-off honestly: personal baselines, a rule that requires two sensors to agree, and a CUSUM that adds up several mildly-off nights. At the same false-alarm budget of about three a year, it catches 79% of simulated illnesses versus 74% for a same-night two-metric rule and 40% for resting heart rate alone. The ablations also showed one of my own ideas, a baseline guard, made things worse, so I turned it off."

## Walk the code in this order

1. **`vigil/metrics.py`**: five scored metrics plus sleep (shown, not scored, because short sleep has too many harmless causes). Each has an *adverse direction* and a *minimum spread*. The minimum spread stops a very stable metric from turning a tiny wiggle into a huge z-score (SpO2 is reported in whole percent, so its minimum is 1 point).
2. **`vigil/ingest/apple_health.py`**: streams `export.xml` with `iterparse` and clears finished elements, so memory stays flat on multi-GB exports. A night is noon-to-noon keyed by the wake-up date. HRV, respiratory rate and SpO2 only count overnight samples, because daytime HRV mostly reflects activity. Sleep takes the largest single source per night so iPhone and Watch are not double-counted.
3. **`vigil/ingest/oura.py`**: Oura API v2 field names come from Oura's OpenAPI spec. Main sleep is the `long_sleep` period. Temperature deviation comes from daily readiness.
4. **`vigil/detect.py`**: the core. One loop over nights, online, so it only ever uses the past (no look-ahead, which matters if this runs on a phone each morning).
5. **`vigil/simulate.py`**: why simulation, and what is assumed.
6. **`vigil/evaluate.py`**: how methods are compared fairly.

## Design decisions you'll be asked about

**Why personal baselines instead of population thresholds?** Resting heart rate varies from the 40s to the 80s between healthy people. A population cut-off would be permanently on for some people and never fire for others. What matters is change relative to *your* normal.

**Why median and MAD?** They're robust: one wild night barely moves them. MAD × 1.4826 matches the standard deviation for normally distributed data, so the z-scores are on a familiar scale. Be honest that the evaluation showed no difference from mean/SD on this simulator, and why (no sensor glitches simulated).

**Why the second-highest z-score?** It's the cleanest way to say "at least two sensors agree". One metric can go wild for boring reasons (a loose band ruins HRV; one drink raises heart rate). Illness tends to move several at once. The ablation is the evidence: using the single worst metric instead can't get false alarms under budget at all.

**What is a CUSUM?** Cumulative sum. Each night add (signal − allowance), never go below zero, alarm when the total crosses a threshold. A healthy night has a signal below the allowance, so the total drains back to zero. Several mildly elevated nights in a row accumulate. Capping each night's contribution at 2.5 means one terrible night can't trigger it alone. It comes from industrial quality control (Page, 1954), and Mishra et al. used a CUSUM-style detector on smartwatch heart rate for early COVID-19 detection.

**How did you pick the thresholds?** Every method has one sensitivity knob. I swept it on a development cohort, picked the most sensitive setting that stays under 1 false alarm per 100 healthy nights, and reported that setting once on a separate test cohort with different random seeds. Comparing methods at their default settings would be meaningless, since any method can catch more by alarming more.

**Why 1 false alarm per 100 nights?** It's about 3.5 a year, a judgment call about what people will tolerate. The operating-curve plot shows every method at every budget, so a reader can pick their own.

**Why bootstrap over people, not episodes?** Episodes from the same person aren't independent (same physiology, same baseline). Resampling people respects that. The Vigil-vs-same-night difference is paired, because both methods ran on the same simulated people.

**The guard that hurt.** Leaving nights after an alert out of the baseline sounds right. But for a *false* alarm, the nights you drop are ones that looked bad, so the baseline drifts toward your best nights and more ordinary nights look abnormal. That is selection bias. With a 30-night median, a week of illness barely moves the baseline anyway. When an experiment contradicts your intuition, report it and change the default; that's the story to tell.

**Lead time.** The median lead is 0 days for every method: alerts land on the day symptoms start. About half of catches come before symptoms. Don't oversell "days of warning".

## Questions to expect, and honest answers

- *How would you validate this on real data?* Recruit people who wear a device and report symptom onset (or test results), freeze the algorithm and thresholds first, then measure sensitivity per episode and false alarms per healthy night, with confidence intervals by person. Watch for label noise: people misremember onset dates.
- *What about the menstrual cycle?* Skin temperature rises in the luteal phase. Without cycle-aware baselines this would alert on a normal cycle. Fix: model the cycle phase (Oura and Apple both estimate it) and compare against the same phase of past cycles.
- *A new watch, travel, a new training block?* Baselines shift. Options: detect change points and re-learn the baseline quickly, or suppress alerts for a few days after a known device change or time-zone jump.
- *Could this run on-device?* Yes. Per night it needs the last 30 values per metric and a single number of CUSUM state. That's tiny, and no data has to leave the phone.
- *Is this a medical device?* As written it's general wellness: it says "unlike your usual", never "you have X". Claiming to detect a specific disease would make it software as a medical device, with FDA requirements.
- *Why simulate instead of using a public dataset?* Labelled onset dates with nightly wearable data are rare and mostly not public. The simulator makes every assumption explicit and lets you measure against a known truth. The weakness is that the result depends on those assumptions (see Limitations in the README).

## Things to try next (good interview material)

1. Add sensor glitches to the simulator and re-run the median vs mean ablation.
2. Cycle-aware temperature baselines.
3. Run `vigil analyze` on your own Apple Health export and look at what it flags. Real data will surprise you; that's the point.
