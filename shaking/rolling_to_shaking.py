"""PGA exceedance with no correction, a constant shift and a straight line (both from the last 100 events).

The magnitude error and interval of every event in the last half of each sequence are moved to a magnitude-5
scenario, for all events and for the 10% largest ones (small events alone would hide the underestimation of
large events).

    python shaking/rolling_to_shaking.py --tables DIR --out results/review/shaking_rolling.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "shaking"), str(ROOT / "magnitude")]

from calib.io import load_table  # noqa: E402
from magnitude_to_shaking import evaluate  # noqa: E402
from window_study import rolling  # noqa: E402


def event_table(path):
    t = load_table(path, "dl")
    w = 1 / t["sd"] ** 2
    g = t.assign(w=w, wm=w * t["m_pred"]).groupby("event_id")
    e = pd.DataFrame({"m": g.wm.sum() / g.w.sum(), "sd": g.w.sum() ** -0.5, "m_true": g.m_true.first(), "time": g.time.first()})
    return e.sort_values("time").reset_index()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["AQ2009GM_gauss", "InstanceGM_units"])
    a = p.parse_args(argv)
    out = []
    for model in a.models:
        for f in sorted((a.tables / model).glob("*_dl.csv")):
            e = event_table(f)
            m, y = e.m.to_numpy(), e.m_true.to_numpy()
            tail = np.arange(len(e)) >= len(e) // 2
            rows = [e[tail].assign(method="none", m_hat=m[tail], sigma_m=e.sd[tail])]
            for name, lin in (("shift", False), ("line", True)):
                c, h = rolling(m, y, 100, linear=lin)
                rows.append(e[tail].assign(method=name, m_hat=c[tail], sigma_m=h[tail] / 1.96))
            t = pd.concat(rows)
            big = t.m_true >= np.quantile(y[tail], 0.9)
            for group, s in (("all", t), ("largest 10%", t[big])):
                r = evaluate(s.assign(k="all", mode="all")[["event_id", "m_true", "method", "k", "mode", "m_hat", "sigma_m"]])[0]
                r = r[(r.Ms == 5.0) & (r.threshold == 0.1)]
                out.append(r.assign(model=model, region=f.name[:-7], group=group, n_events=len(s) // 3))
    r = pd.concat(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out, index=False)
    print(r.groupby(["group", "model", "method"])[["missed_hazard", "mae", "brier", "brier_ref"]].mean().round(4).to_string())
    print((100 * r.pivot_table(index=["model", "region"], columns=["group", "method"], values="missed_hazard")).round(2).to_string())


if __name__ == "__main__":
    main()
