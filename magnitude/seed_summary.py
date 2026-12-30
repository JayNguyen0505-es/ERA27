"""Spread of the main results over three training runs of each magnitude model (same event split).

    python magnitude/seed_summary.py --tables magnitude/outputs/tables --models-dir magnitude/outputs --out results/review/seeds.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calib.io import load_table  # noqa: E402
from online_study import event_stream  # noqa: E402
from window_study import rolling  # noqa: E402

RUNS = [("AQ2009GM", 0, "AQ2009GM_gauss", "magnitude/AQ2009GM_gauss"), ("AQ2009GM", 1, "AQ2009GM_s1", "magnitude_seeds/AQ2009GM_s1"),
        ("AQ2009GM", 2, "AQ2009GM_s2", "magnitude_seeds/AQ2009GM_s2"),
        ("InstanceGM", 0, "InstanceGM_units", "magnitude/InstanceGM_gauss"),
        ("InstanceGM", 1, "InstanceGM_s1", "magnitude_seeds/InstanceGM_s1"),
        ("InstanceGM", 2, "InstanceGM_s2", "magnitude_seeds/InstanceGM_s2")]


def region_row(job):
    model, run, f = job
    g = event_stream(load_table(f, "dl"), ("all",), 0).sort_values(["time", "event_id"])
    m, y = g.m_pred.to_numpy(), g.m_true.to_numpy()
    t = np.arange(len(m)) >= len(m) // 2
    big = y[t] >= np.quantile(y[t], 0.9)
    o = {"model": model, "run": run, "region": f.name[:-7], "bias": (m - y).mean()}
    for name, linear in (("shift", False), ("line", True)):
        c, h = rolling(m, y, 100, linear=linear)
        e = (c - y)[t]
        o |= {f"{name}_mae": np.abs(e).mean(), f"{name}_coverage": (np.abs(e) <= h[t]).mean(), f"{name}_bias_top10": e[big].mean()}
    return o


def in_domain(job):
    """Coverage of the independent-station interval, all stations, held-out events of the training dataset."""
    model, run, f = job
    d = pd.read_csv(f, usecols=["m_true", "m_pred", "logvar", "source_id"])
    w = np.exp(-d.logvar)
    g = pd.DataFrame({"id": d.source_id, "w": w, "wm": w * d.m_pred, "y": d.m_true}).groupby("id").agg(
        w=("w", "sum"), wm=("wm", "sum"), y=("y", "first"), k=("w", "size"))
    g = g[g.k >= 2]
    e = (g.wm / g.w - g.y).abs()
    return {"model": model, "run": run, "n_events": len(g), "independent_coverage": (e <= 1.96 / np.sqrt(g.w)).mean(), "mae": e.mean()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    jobs = [(m, r, f) for m, r, t, _ in RUNS for f in sorted((a.tables / t).glob("*_dl.csv"))]
    held = [(m, r, a.models_dir / d / "test_predictions.csv") for m, r, _, d in RUNS]
    with ProcessPoolExecutor(a.workers) as ex:
        t, h = pd.DataFrame(ex.map(region_row, jobs)), pd.DataFrame(ex.map(in_domain, held))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    h.to_csv(a.out.with_name(a.out.stem + "_in_domain.csv"), index=False)
    print(h.round(4).to_string(index=False))
    print(t.groupby(["model", "run"]).mean(numeric_only=True).round(3).to_string())
    print(t.groupby(["model", "run"])[["bias", "shift_coverage", "line_coverage"]].agg(["min", "max"]).round(3).to_string())
    s = t.pivot(index=["model", "region"], columns="run", values="bias")
    s["spread"] = s.max(axis=1) - s.min(axis=1)
    print(s.round(3).to_string())
    c = t.assign(better=t.line_mae < t.shift_mae)
    print(c.groupby(["model", "run"]).better.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
