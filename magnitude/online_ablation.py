"""Is the gain of online calibration due to adaptation, or only to using more events?

Every method is scored on the same events: the last half of each sequence, all stations.
    static30 / static100   bias and conformal width from the first 30 / 100 events, then fixed
    expanding              running mean bias and conformal width recomputed from all past events
    rolling100             the same from the last 100 events
    ewma_expanding         EWMA bias, conformal width from all past online errors
    ewma_aci               EWMA bias and adaptive conformal width (the online method of the report)

    python magnitude/online_ablation.py --tables DIR --predictions DIR --out FILE.csv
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
from calib.online import online_intervals, track_bias  # noqa: E402
from online_study import event_stream  # noqa: E402


def causal_bands(r, alpha=0.05, n0=30, half_life=20):
    """{method: (bias, half-width)} for events n0.., each using errors of earlier events only."""
    n, out = len(r), {}
    for m in (30, 100):
        b, h = r[:m].mean(), conformal_quantile(np.abs(r[:m] - r[:m].mean()), alpha)
        out[f"static{m}"] = (np.full(n, b), np.full(n, h))
    for name, w in (("expanding", None), ("rolling100", 100)):
        b, h = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(n0, n):
            past = r[max(0, t - w) if w else 0:t]
            b[t], h[t] = past.mean(), conformal_quantile(np.abs(past - past.mean()), alpha)
        out[name] = (b, h)
    eb = np.concatenate([np.full(n0, r[:n0].mean()), track_bias(r[n0:], r[:n0], "ewma", half_life)])
    s = np.abs(r - eb)
    h = np.full(n, np.nan)
    for t in range(n0, n):
        h[t] = conformal_quantile(s[:t], alpha)
    out["ewma_expanding"] = (eb, h)
    b, h = online_intervals(r, r[:n0], n0, "ewma", "aci")
    out["ewma_aci"] = (np.r_[np.full(n0, np.nan), b], np.r_[np.full(n0, np.nan), h])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["AQ2009GM_gauss", "InstanceGM_gauss"])
    a = p.parse_args(argv)
    rows = []
    for model in a.models:
        for f in sorted((a.tables / model).glob("*_dl.csv")):
            g = event_stream(load_table(f, "dl"), ("all",), 0).sort_values(["time", "event_id"])
            r, y = (g.m_pred - g.m_true).to_numpy(), g.m_true.to_numpy()
            tail = np.arange(len(r)) >= len(r) // 2
            for name, (b, h) in causal_bands(r).items():
                c = g.m_pred.to_numpy() - b
                ok = np.abs(c - y) <= h
                rows.append({"model": model, "region": f.name[:-7], "method": name, "n_test": int(tail.sum()),
                             "coverage": ok[tail].mean(), "mean_width": (2 * h)[tail].mean(),
                             "interval_score": interval_score((c - h)[tail], (c + h)[tail], y[tail]).mean(),
                             "mae": np.abs(c - y)[tail].mean(),
                             "drift": r[tail].mean() - r[:30].mean()})
    t = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    for c in ("coverage", "mean_width", "interval_score"):
        print(c)
        print(t.pivot_table(index=["model", "region"], columns="method", values=c).round(3).to_string())


if __name__ == "__main__":
    main()
