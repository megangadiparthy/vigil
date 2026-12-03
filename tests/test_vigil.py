import json
from datetime import datetime, date

import numpy as np
import pandas as pd
import pytest

from vigil.detect import DetectorConfig, calibrate, detect, episodes
from vigil.evaluate import Score, score_person
from vigil.ingest import load_apple_health, load_csv, load_oura_json
from vigil.ingest.apple_health import night_of
from vigil.report import render_report
from vigil.simulate import Episode, simulate_person, to_apple_export_xml


def flat_person(n=80, seed=0):
    """Healthy, steady nights with small noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D", name="night")
    return pd.DataFrame({
        "resting_hr": 55 + rng.normal(0, 1.5, n).round(),
        "hrv": 60 + rng.normal(0, 6, n).round(),
        "resp_rate": 14 + rng.normal(0, 0.3, n).round(1),
        "temp": 35.2 + rng.normal(0, 0.08, n).round(2),
        "spo2": 97 + rng.normal(0, 0.6, n).round(),
        "sleep_hours": 7 + rng.normal(0, 0.5, n),
    }, index=idx)


# --- night keying -------------------------------------------------------------

def test_night_of_uses_noon_to_noon_window():
    assert night_of(datetime(2026, 3, 1, 23, 30)) == date(2026, 3, 2)   # bedtime belongs to the next morning
    assert night_of(datetime(2026, 3, 2, 6, 45)) == date(2026, 3, 2)    # waking up
    assert night_of(datetime(2026, 3, 2, 11, 59)) == date(2026, 3, 2)
    assert night_of(datetime(2026, 3, 2, 12, 0)) == date(2026, 3, 3)    # afternoon counts toward tonight


# --- detector -----------------------------------------------------------------

def test_quiet_data_raises_no_alerts():
    res = detect(flat_person())
    assert res.alerts == []
    # nothing is judged until there are 14 nights of history
    assert res.nights["signal"].iloc[:14].isna().all()
    assert res.nights["signal"].iloc[20:].notna().all()


def test_one_metric_spike_alone_does_not_alert():
    df = flat_person()
    df.iloc[50, df.columns.get_loc("resting_hr")] += 25   # one wild metric, one night
    res = detect(df)
    assert res.alerts == []


def test_two_metrics_way_off_alert_same_night_with_reasons():
    df = flat_person()
    df.iloc[50, df.columns.get_loc("resting_hr")] += 12
    df.iloc[50, df.columns.get_loc("temp")] += 0.8
    res = detect(df)
    assert [a.night for a in res.alerts] == [df.index[50]]
    a = res.alerts[0]
    assert a.kind == "same-night"
    assert {d["metric"] for d in a.drivers} >= {"resting_hr", "temp"}
    assert "vs your usual" in a.summary


def test_several_mildly_off_nights_trigger_trend_alert():
    df = flat_person()
    for i in range(50, 55):  # five nights, each only moderately off
        df.iloc[i, df.columns.get_loc("resting_hr")] += 2.5
        df.iloc[i, df.columns.get_loc("hrv")] -= 10
        df.iloc[i, df.columns.get_loc("temp")] += 0.16
    res = detect(df)
    assert len(res.alerts) == 1
    a = res.alerts[0]
    assert a.kind == "trend"
    assert df.index[51] <= a.night <= df.index[54]
    same_night_only = detect(df, DetectorConfig(use_trend=False))
    assert same_night_only.alerts == []


def test_adverse_direction_only():
    df = flat_person()
    for i in range(50, 56):  # resting HR *down*, HRV *up*: a great week, not a warning
        df.iloc[i, df.columns.get_loc("resting_hr")] -= 8
        df.iloc[i, df.columns.get_loc("hrv")] += 30
    assert detect(df).alerts == []


def test_cooldown_gives_one_alert_per_episode():
    df = flat_person()
    for i in range(50, 57):
        df.iloc[i, df.columns.get_loc("resting_hr")] += 10
        df.iloc[i, df.columns.get_loc("temp")] += 0.7
    res = detect(df)
    assert len(res.alerts) == 1
    assert len(episodes(res.alerts)) == 1


def test_missing_metrics_and_nights_are_tolerated():
    df = flat_person()
    df.iloc[30:40, :] = np.nan
    df["spo2"] = np.nan
    res = detect(df)
    assert res.nights["signal"].iloc[30:40].isna().all()
    assert res.alerts == []


def test_guard_leaves_alert_nights_out_of_baseline():
    df = flat_person()
    df.iloc[50, df.columns.get_loc("resting_hr")] += 12
    df.iloc[50, df.columns.get_loc("temp")] += 0.8
    res = detect(df, DetectorConfig(use_guard=True, guard_days=5))
    assert not res.nights["in_baseline"].iloc[49:56].any()
    assert res.nights["in_baseline"].iloc[56:].all()


def test_calibrate_meets_target_on_healthy_data():
    df, _ = simulate_person(3)
    cfg = calibrate(df, target_per_100_nights=0.5)
    res = detect(df, cfg)
    judged = np.isfinite(res.nights["signal"]).sum()
    assert 100 * len(res.alerts) / judged <= 0.5 or cfg.cusum_h == 8.0


# --- evaluation scoring ---------------------------------------------------------

def test_score_person_counts_hits_lead_and_false_alarms():
    nights = pd.date_range("2025-01-01", periods=100, freq="D")
    ep = Episode(onset=nights[60], lead_days=2, full_days=4, severity="moderate", effects={})
    alerts = [nights[20], nights[59], nights[63], nights[90]]
    s = score_person(alerts, nights, [ep])
    assert s.detected == 1 and s.lead_days == [1] and s.early == 1
    assert s.false_alerts == 2          # nights 20 and 90; night 63 is during the illness
    assert s.healthy_nights < 100


def test_alert_before_body_changes_is_not_a_hit():
    nights = pd.date_range("2025-01-01", periods=100, freq="D")
    ep = Episode(onset=nights[60], lead_days=1, full_days=4, severity="mild", effects={})
    s = score_person([nights[57]], nights, [ep])
    assert s.detected == 0


# --- ingest -------------------------------------------------------------------

def test_apple_export_round_trip(tmp_path):
    df, _ = simulate_person(11)
    path = tmp_path / "export.xml"
    to_apple_export_xml(df, str(path))
    parsed = load_apple_health(path)
    for col in ["resting_hr", "hrv", "resp_rate", "temp", "spo2"]:
        a, b = df[col].reindex(parsed.index), parsed[col]
        assert (a.isna() == b.isna()).all(), col
        assert np.allclose(a.dropna(), b.dropna()), col
    assert np.allclose(df["sleep_hours"].dropna(), parsed["sleep_hours"].dropna(), atol=1e-3)


def test_apple_ignores_daytime_hrv_and_converts_spo2(tmp_path):
    xml = """<?xml version="1.0"?><HealthData>
 <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" sourceName="Watch" unit="ms" startDate="2026-03-02 03:00:00 -0800" endDate="2026-03-02 03:00:00 -0800" value="50"/>
 <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" sourceName="Watch" unit="ms" startDate="2026-03-02 15:00:00 -0800" endDate="2026-03-02 15:00:00 -0800" value="20"/>
 <Record type="HKQuantityTypeIdentifierOxygenSaturation" sourceName="Watch" unit="%" startDate="2026-03-02 02:00:00 -0800" endDate="2026-03-02 02:00:00 -0800" value="0.96"/>
 <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Watch" startDate="2026-03-01 23:00:00 -0800" endDate="2026-03-02 06:00:00 -0800" value="HKCategoryValueSleepAnalysisAsleepCore"/>
 <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone" startDate="2026-03-01 22:30:00 -0800" endDate="2026-03-02 06:30:00 -0800" value="HKCategoryValueSleepAnalysisInBed"/>
 <Record type="HKQuantityTypeIdentifierRestingHeartRate" sourceName="Watch" unit="count/min" startDate="bad" endDate="bad" value="x"/>
</HealthData>"""
    path = tmp_path / "e.xml"
    path.write_text(xml)
    df = load_apple_health(path)
    row = df.loc["2026-03-02"]
    assert row["hrv"] == 50          # the 3 pm sample is ignored
    assert row["spo2"] == 96         # 0.96 -> 96 %
    assert row["sleep_hours"] == 7   # "InBed" is not sleep
    assert np.isnan(row["resting_hr"])  # malformed record skipped, not fatal


def test_oura_json_main_sleep_and_temperature(tmp_path):
    sleep = {"data": [
        {"day": "2026-03-02", "type": "long_sleep", "lowest_heart_rate": 52, "average_hrv": 61,
         "average_breath": 14.2, "total_sleep_duration": 27000},
        {"day": "2026-03-02", "type": "late_nap", "lowest_heart_rate": 60, "average_hrv": 40,
         "average_breath": 15.0, "total_sleep_duration": 1800},
        {"day": "2026-03-03", "type": "deleted", "lowest_heart_rate": 99},
    ], "next_token": None}
    readiness = {"data": [{"day": "2026-03-02", "temperature_deviation": 0.31},
                          {"day": "2026-03-03", "temperature_deviation": -0.1}]}
    p1, p2 = tmp_path / "s.json", tmp_path / "r.json"
    p1.write_text(json.dumps(sleep)); p2.write_text(json.dumps(readiness))
    df = load_oura_json(p1, p2)
    r = df.loc["2026-03-02"]
    assert (r["resting_hr"], r["hrv"], r["resp_rate"], r["temp"]) == (52, 61, 14.2, 0.31)
    assert r["sleep_hours"] == 7.5
    assert np.isnan(df.loc["2026-03-03", "resting_hr"])   # deleted sleep ignored
    assert df.loc["2026-03-03", "temp"] == -0.1


def test_csv_loader(tmp_path):
    path = tmp_path / "n.csv"
    path.write_text("night,resting_hr,hrv\n2026-01-01,55,60\n2026-01-03,56,58\n")
    df = load_csv(path)
    assert len(df) == 3 and np.isnan(df.loc["2026-01-02", "resting_hr"])
    with pytest.raises(ValueError):
        load_csv(path, date_column="date")


# --- report -------------------------------------------------------------------

def test_report_renders_alerts_and_disclaimer():
    df, eps = simulate_person(7)
    res = detect(df)
    html = render_report(res, truth=eps)
    assert "<svg" in html and "not a medical device" in html
    for a in res.alerts:
        assert f"{a.night:%b} {a.night.day}" in html
