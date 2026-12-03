"""Command line: ``vigil analyze``, ``vigil demo``, ``vigil evaluate``."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .detect import DetectorConfig, calibrate, detect
from .evaluate import ABLATIONS, METHODS, compare, paired_diff_ci
from .ingest import load_apple_health, load_csv, load_oura_json
from .report import operating_curve_svg, render_report
from .simulate import simulate_cohort, simulate_person, to_apple_export_xml


def _load(path: str, source: str, readiness: str | None) -> pd.DataFrame:
    if source == "auto":
        source = "apple" if path.endswith(".xml") else "oura" if path.endswith(".json") else "csv"
    if source == "apple":
        return load_apple_health(path)
    if source == "oura":
        return load_oura_json(path, readiness)
    return load_csv(path)


def cmd_analyze(a: argparse.Namespace) -> int:
    df = _load(a.path, a.source, a.readiness)
    if df.dropna(how="all").empty:
        print("No usable nights found in that file.", file=sys.stderr)
        return 1
    cfg = DetectorConfig(cusum_h=a.h) if a.h else DetectorConfig()
    if a.calibrate:
        cfg = calibrate(df, target_per_100_nights=a.calibrate, base=cfg)
        print(f"Calibrated alarm level: {cfg.cusum_h:g}")
    res = detect(df, cfg)
    print(f"{int(df.notna().any(axis=1).sum())} nights with data, {len(res.alerts)} alerts")
    for al in res.alerts:
        print(f"  {al.night:%Y-%m-%d}  {al.kind:<10}  {al.summary}")
    Path(a.out).write_text(render_report(res, source=Path(a.path).name), encoding="utf-8")
    print(f"Report: {a.out}")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, eps = simulate_person(a.seed)
    xml_path = out / "demo_export.xml"
    to_apple_export_xml(df, str(xml_path))
    parsed = load_apple_health(xml_path)      # round-trip through the real parser
    res = detect(parsed)
    (out / "demo_report.html").write_text(
        render_report(res, title="Vigil demo (simulated person)", truth=eps,
                      source="simulated Apple Health export"), encoding="utf-8")
    print(f"Simulated {len(df)} nights with {len(eps)} illnesses; Vigil raised {len(res.alerts)} alerts.")
    for ep in eps:
        print(f"  illness: symptoms began {ep.onset:%Y-%m-%d} ({ep.severity}, body changed {ep.lead_days}d earlier)")
    for al in res.alerts:
        print(f"  alert:   {al.night:%Y-%m-%d}  {al.summary}")
    print(f"Wrote {xml_path} and {out / 'demo_report.html'}")
    return 0


def _compare_one(args):
    name, table, dev_seed, test_seed, n_dev, n_test, budget = args
    dev = simulate_cohort(n_dev, seed=dev_seed)
    test = simulate_cohort(n_test, seed=test_seed)
    methods = (METHODS if table == "methods" else ABLATIONS)
    rows, curves, per_person = compare(dev, test, budget, {name: methods[name]})
    return table, name, rows, curves[name], per_person[name]


def cmd_evaluate(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, "methods", 1, 2, a.dev, a.test, a.budget) for n in METHODS]
    jobs += [(n, "ablations", 1, 2, a.dev, a.test, a.budget) for n in ABLATIONS if n != "Vigil, full"]
    results = {"methods": {}, "ablations": {}}
    curves, people = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for table, name, rows, curve, pp in ex.map(_compare_one, jobs):
            results[table][name] = rows
            people[(table, name)] = pp
            if table == "methods":
                curves[name] = curve
    methods = pd.concat([results["methods"][n] for n in METHODS], ignore_index=True)
    full = methods[methods["method"] == "Vigil"].assign(method="Vigil, full")
    abl = pd.concat([full] + [results["ablations"][n] for n in ABLATIONS if n != "Vigil, full"], ignore_index=True)

    vig_det, eps = people[("methods", "Vigil")]
    diffs = {}
    for key, (det, _) in people.items():
        if key != ("methods", "Vigil"):
            pt, lo, hi = paired_diff_ci(vig_det, det, eps)
            diffs[key[1]] = {"vigil_minus_this": round(pt, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)}

    (out / "operating_curves.svg").write_text(operating_curve_svg(curves, budgets=(a.budget,)), encoding="utf-8")
    payload = {
        "budget_false_alarms_per_100_nights": a.budget,
        "dev_people": a.dev, "test_people": a.test,
        "methods": methods.to_dict(orient="records"),
        "ablations": abl.to_dict(orient="records"),
        "paired_sensitivity_differences": diffs,
        "dev_curves": {k: v.to_dict(orient="records") for k, v in curves.items()},
    }
    (out / "evaluation.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    cols = ["method", "sensitivity", "caught_before_symptoms", "median_lead_days",
            "false_alarms_per_100_nights", "false_alarms_per_year", "sens_moderate", "sens_mild",
            "sens_ci_low", "sens_ci_high", "met_budget"]
    print(methods[cols].to_string(index=False))
    print()
    print(abl[cols].to_string(index=False))
    print()
    for k, v in diffs.items():
        print(f"Vigil minus {k}: {v['vigil_minus_this']:+.3f} (95% CI {v['ci_low']:+.3f} to {v['ci_high']:+.3f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vigil", description="Personal-baseline early warning for wearable data.")
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="run on your own export")
    an.add_argument("path", help="Apple Health export.xml, Oura sleep JSON, or a CSV")
    an.add_argument("--source", choices=["auto", "apple", "oura", "csv"], default="auto")
    an.add_argument("--readiness", help="Oura daily_readiness JSON (for temperature)")
    an.add_argument("--h", type=float, help="trend alarm level (default 3.0)")
    an.add_argument("--calibrate", type=float, metavar="PER_100",
                    help="pick the alarm level that gives at most this many alerts per 100 nights")
    an.add_argument("--out", default="vigil_report.html")
    an.set_defaults(fn=cmd_analyze)

    de = sub.add_parser("demo", help="simulate a person, export, parse, detect, report")
    de.add_argument("--seed", type=int, default=6)
    de.add_argument("--out", default="examples")
    de.set_defaults(fn=cmd_demo)

    ev = sub.add_parser("evaluate", help="compare methods on simulated cohorts")
    ev.add_argument("--dev", type=int, default=100, help="people in the tuning cohort")
    ev.add_argument("--test", type=int, default=200, help="people in the test cohort")
    ev.add_argument("--budget", type=float, default=1.0, help="false alarms allowed per 100 healthy nights")
    ev.add_argument("--workers", type=int, default=2)
    ev.add_argument("--out", default="results")
    ev.set_defaults(fn=cmd_evaluate)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
