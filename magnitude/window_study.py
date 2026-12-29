"""Sensitivity of the rolling calibration: window size, label delay and a magnitude-dependent bias correction.

All variants are scored on the last half of each sequence, all stations, and use past events only.

    python magnitude/window_study.py --tables DIR --out results/review/window_study.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calib.conformal import conformal_quantile  # noqa: E402
from calib.io import load_table  # noqa: E402
from calib.metrics import interval_score  # noqa: E402
from online_study import event_stream  # noqa: E402


def rolling(m, y, window, delay=0, linear=False, n0=30, alpha=0.05):
    """(centre, half-width) per event; the labels of the last ``delay`` events are not yet known.

    linear=True predicts the label from the estimate by least squares (corrects compression);
    otherwise the mean error is subtracted.
    """
    c, h = np.full(len(m), np.nan), np.full(len(m), np.nan)
    for t in range(n0 + delay, len(m)):
        s = slice(max(0, t - delay - window), t - delay)
        a, b = np.polyfit(m[s], y[s], 1) if linear else (1.0, (y[s] - m[s]).mean())
        c[t] = a * m[t] + b
        h[t] = conformal_quantile(np.abs(a * m[s] + b - y[s]), alpha)
    return c, h


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["AQ2009GM_gauss", "InstanceGM_units"])
    a = p.parse_args(argv)
    variants = [(w, 0, False) for w in (50, 100, 150, 200)] + [(100, d, False) for d in (10, 25, 50)] + [(100, 0, True), (200, 0, True)]
    rows = []
    for model in a.models:
        for f in sorted((a.tables / model).glob("*_dl.csv")):
            g = event_stream(load_table(f, "dl"), ("all",), 0).sort_values(["time", "event_id"])
            m, y = g.m_pred.to_numpy(), g.m_true.to_numpy()
            tail = np.arange(len(m)) >= len(m) // 2
            big = tail & (y >= np.quantile(y[tail], 0.9))
            for w, d, lin in variants:
                c, h = rolling(m, y, w, d, lin)
                e = c - y
                rows.append({"model": model, "region": f.name[:-7], "window": w, "delay": d,
                             "correction": "linear" if lin else "shift", "n_test": int(tail.sum()),
                             "coverage": (np.abs(e) <= h)[tail].mean(), "mean_width": 2 * h[tail].mean(),
                             "interval_score": interval_score((c - h)[tail], (c + h)[tail], y[tail]).mean(),
                             "mae": np.abs(e[tail]).mean(), "bias_top10": e[big].mean(),
                             "coverage_top10": (np.abs(e) <= h)[big].mean(), "n_top10": int(big.sum())})
    t = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    k = ["correction", "delay", "window"]
    s = t.groupby(k)[["coverage", "mean_width", "interval_score", "mae", "bias_top10", "coverage_top10"]].mean()
    s["cov_min"], s["cov_max"] = t.groupby(k).coverage.min(), t.groupby(k).coverage.max()
    print(s.round(3).to_string())
    print(t.pivot_table(index=["model", "region"], columns=k, values="interval_score").round(2).to_string())
    print(t.pivot_table(index=["model", "region"], columns=k, values="coverage").round(3).to_string())


if __name__ == "__main__":
    main()
