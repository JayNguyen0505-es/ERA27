"""95% bootstrap intervals for the updating and correction tables (events resampled within each sequence).

The same resampled events are used for every method and for both models of a sequence, so differences are paired.

    python magnitude/bootstrap_updates.py --tables DIR --out results/review/bootstrap_updates.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calib.io import load_table  # noqa: E402
from calib.metrics import interval_score  # noqa: E402
from online_ablation import causal_bands  # noqa: E402
from online_study import event_stream  # noqa: E402
from window_study import rolling  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["AQ2009GM_gauss", "InstanceGM_units"])
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    boots, points, counts = {}, {}, []
    for model in a.models:
        for f in sorted((a.tables / model).glob("*_dl.csv")):
            region = f.name[:-7]
            g = event_stream(load_table(f, "dl"), ("all",), 0).sort_values(["time", "event_id"])
            m, y = g.m_pred.to_numpy(), g.m_true.to_numpy()
            tail = np.arange(len(m)) >= len(m) // 2
            big = (y >= np.quantile(y[tail], 0.9))[tail]
            counts.append((model, region, int(tail.sum()), int(big.sum()), y[tail][big].min()))
            bands = {k: (m - b, h) for k, (b, h) in causal_bands(m - y).items()}
            bands["line100"] = rolling(m, y, 100, linear=True)
            seed = sum(map(ord, region))
            idx = np.random.default_rng(seed).integers(0, tail.sum(), (a.n_boot, tail.sum()))
            for name, (c, h) in bands.items():
                e, h = (c - y)[tail], h[tail]
                v = {"coverage": np.abs(e) <= h, "mean_width": 2 * h, "mae": np.abs(e),
                     "interval_score": interval_score(-h, h, -e)}
                for q, x in v.items():
                    boots.setdefault((name, q), []).append(x[idx].mean(1))
                    points.setdefault((name, q), []).append(x.mean())
                for q, x in (("bias_top10", e), ("coverage_top10", v["coverage"])):
                    w = big[idx]
                    boots.setdefault((name, q), []).append((x[idx] * w).sum(1) / np.maximum(w.sum(1), 1))
                    points.setdefault((name, q), []).append(x[big].mean())
    rows = []
    for (name, q), b in boots.items():
        b, x = np.mean(b, 0), np.mean(points[name, q])
        d = b - np.mean(boots["rolling100", q], 0)
        rows.append({"method": name, "quantity": q, "value": x, "lo": np.quantile(b, .025), "hi": np.quantile(b, .975),
                     "minus_rolling100": x - np.mean(points["rolling100", q]), "diff_lo": np.quantile(d, .025),
                     "diff_hi": np.quantile(d, .975)})
    t = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    print(t.sort_values(["quantity", "method"]).round(3).to_string(index=False))
    print(pd.DataFrame(counts, columns=["model", "region", "n_test", "n_largest", "min_mag"]).to_string(index=False))


if __name__ == "__main__":
    main()
