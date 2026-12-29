"""Separate the possible causes of the regional DL bias: waveform preprocessing, catalogue labels, model transfer.

A  same_trace   Central Italy 2016 records that exist both in InstanceGM (deconvolved by its authors) and in our
                raw download: predictions of each model on both versions of the same record.
B  same_event   L'Aquila 2009 events that exist in both AQ2009GM and InstanceGM: difference of the two catalogue
                labels, and predictions on both versions of the same station record.
C  cross        each model on held-out events of the other training dataset (SeisBench waveforms only).

    python magnitude/bias_diagnosis.py --aq-model AQ/model.pt --inst-model INST/model.pt \
        --run data/e2e/central_italy --out magnitude/outputs/bias_diagnosis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dl.data import event_split_labels, hypocentral_distance_km, load_dataset  # noqa: E402
from dl.magnet import DEFAULT_PRE, DEFAULT_WINDOW, MagnitudePredictor  # noqa: E402

ACCEL = ("HN", "HL", "HG")


def prepare(md, p_col):
    ch = next(c for c in ("station_channels", "station_channel", "trace_channel") if c in md)
    out = pd.DataFrame({"row": np.arange(len(md)), "event": md["source_id"].astype(str).to_numpy(),
                        "origin": pd.to_datetime(md["source_origin_time"], utc=True, format="mixed").to_numpy(),
                        "lat": md["source_latitude_deg"].to_numpy(float), "lon": md["source_longitude_deg"].to_numpy(float),
                        "mag": md["source_magnitude"].to_numpy(float),
                        "mag_type": md["source_magnitude_type"].astype(str).to_numpy(),
                        "station": (md["station_network_code"].astype(str) + "." + md["station_code"].astype(str)).to_numpy(),
                        "band": md[ch].astype(str).str[:2].to_numpy(), "p": md[p_col].to_numpy(float)})
    out["split"] = event_split_labels(md)
    return out[np.isfinite(out["p"]) & (out["p"] > 0) & np.isfinite(out["mag"])]


def window(ds, row, p_col):
    """(3 x window array, hypocentral km, P time) as the training generator builds it."""
    wf, md = ds.get_sample(int(row))
    start = int(round(md[p_col])) - DEFAULT_PRE
    x = np.zeros((3, DEFAULT_WINDOW))
    a, b = max(start, 0), min(start + DEFAULT_WINDOW, wf.shape[1])
    if b > a:
        x[:, a - start:b - start] = wf[:3, a:b]
    return x, hypocentral_distance_km(md)


def predict(models, frame, windows, dist, tag):
    good = [i for i, w in enumerate(windows) if w is not None and np.abs(w).max() > 0]
    for name, m in models.items():
        mu = np.full(len(windows), np.nan)
        for k in range(0, len(good), 256):
            idx = good[k:k + 256]
            mu[idx] = m.predict([windows[i] for i in idx], [dist[i] for i in idx])[0]
        frame[f"{name}_{tag}"] = mu
    amp = np.full(len(windows), np.nan)
    for i in good:
        w = windows[i] - windows[i].mean(axis=1, keepdims=True)
        amp[i] = np.log10(np.abs(w[1:]).max() + 1e-12)
    frame[f"logamp_{tag}"] = amp
    return frame


def ours(run, rows, dist_unused, unit_for):
    """The same records from the raw download, processed as in e2e/magnitude.py."""
    from obspy import UTCDateTime, read_inventory

    from e2e.pipeline import WaveformStore

    st_tab = pd.read_csv(run / "stations.csv")
    store = WaveformStore(run, st_tab["station"], cache_hours=3)
    inv = read_inventory(str(run / "inventory.xml"))
    helper = MagnitudePredictor.__new__(MagnitudePredictor)
    helper.cfg = {"window": DEFAULT_WINDOW, "pre": DEFAULT_PRE}
    out = []
    for r in rows.itertuples():
        t = UTCDateTime(r.p_time)
        net, code = r.station.split(".", 1)
        st = store.span(t - 40, t + 70).select(network=net, station=code).copy()
        try:
            st.detrend("demean")
            st.taper(0.05)
            for tr in st:
                fs = tr.stats.sampling_rate
                tr.remove_response(inventory=inv, output=unit_for(r.band),
                                   pre_filt=(0.05, 0.1, 0.4 * fs, 0.45 * fs), water_level=60)
            out.append(helper.station_window(st, t) if len(st) else None)
        except Exception:
            out.append(None)
    return out


def report(df, by, cols):
    rows = []
    for key, g in df.groupby(by) if by else [("all", df)]:
        for c in cols:
            v = g[c].dropna()
            if len(v):
                ev = g.loc[v.index].groupby("event")[c].mean()
                rows.append({"group": key, "quantity": c, "n_records": len(v), "n_events": len(ev),
                             "mean": ev.mean(), "median_record": v.median(),
                             "se_event": ev.std() / np.sqrt(max(len(ev), 1))})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aq-model", required=True)
    p.add_argument("--inst-model", required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-records", type=int, default=6000)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    models = {"aq": MagnitudePredictor(a.aq_model, a.device), "inst": MagnitudePredictor(a.inst_model, a.device)}
    P_I, P_A = "trace_P_arrival_sample", "trace_p_arrival_sample"
    inst = load_dataset("InstanceGM")
    mi = prepare(inst.metadata, P_I)
    ptime = pd.to_datetime(inst.metadata["trace_P_arrival_time"], utc=True, format="mixed", errors="coerce")

    # ---- A: same record, two preprocessings
    st_tab = pd.read_csv(a.run / "stations.csv").set_index("station")["band"]
    lo, hi = pd.Timestamp("2016-11-15", tz="UTC"), pd.Timestamp("2016-11-17", tz="UTC")
    A = mi[(mi.origin >= lo) & (mi.origin < hi) & mi.station.isin(st_tab.index)].copy()
    A = A[A.band == A.station.map(st_tab)].sort_values("origin").reset_index(drop=True)
    A["p_time"] = [ptime.iloc[r].isoformat() for r in A.row]
    w, d = zip(*[window(inst, r, P_I) for r in A.row])
    A = predict(models, A, list(w), d, "seisbench")
    A = predict(models, A, ours(a.run, A, d, lambda b: "VEL"), d, "ours")
    A = predict(models, A, ours(a.run, A, d, lambda b: "ACC" if b in ACCEL else "VEL"), d, "ours_native")
    for m in models:
        A[f"{m}_effect"] = A[f"{m}_ours"] - A[f"{m}_seisbench"]
        A[f"{m}_effect_native"] = A[f"{m}_ours_native"] - A[f"{m}_seisbench"]
        for t in ("seisbench", "ours"):
            A[f"{m}_bias_{t}"] = A[f"{m}_{t}"] - A.mag
    A["logamp_effect"] = A.logamp_ours - A.logamp_seisbench
    A.to_csv(a.out / "same_trace.csv", index=False)
    A["sensor"] = np.where(A.band.isin(ACCEL), "accelerometer", "velocity")
    colsA = [f"{m}_{x}" for m in models for x in ("effect", "effect_native", "bias_seisbench", "bias_ours")] + ["logamp_effect"]
    rA = report(A, "sensor", colsA)
    rA.to_csv(a.out / "same_trace_summary.csv", index=False)
    print("A same record\n" + rA.round(3).to_string(index=False), flush=True)

    # ---- B: same event, two catalogues
    aq = load_dataset("AQ2009GM")
    ma = prepare(aq.metadata, P_A)
    ea = ma.drop_duplicates("event").sort_values("origin")
    ei = mi[(mi.origin >= ma.origin.min()) & (mi.origin <= ma.origin.max())].drop_duplicates("event").sort_values("origin")
    j = pd.merge_asof(ei, ea, on="origin", direction="nearest", tolerance=pd.Timedelta("2s"), suffixes=("_i", "_a")).dropna(subset=["event_a"])
    j = j[(np.abs(j.lat_i - j.lat_a) < 0.1) & (np.abs(j.lon_i - j.lon_a) < 0.12)].drop_duplicates("event_a")
    j["label_diff"] = j.mag_a - j.mag_i
    j.to_csv(a.out / "same_event_labels.csv", index=False)
    ml = j[(j.mag_type_a.str.upper() == "ML") & (j.mag_type_i.str.upper() == "ML")]
    print(f"B labels: {len(ml)} common ML events, AQ minus INSTANCE mean {ml.label_diff.mean():+.3f} "
          f"median {ml.label_diff.median():+.3f} sd {ml.label_diff.std():.3f}", flush=True)
    B = mi[mi.event.isin(ml.event_i)].merge(ml[["event_i", "event_a"]], left_on="event", right_on="event_i")
    B = B.merge(ma[["event", "station", "band", "row", "mag"]], left_on=["event_a", "station", "band"],
                right_on=["event", "station", "band"], suffixes=("", "_aq")).drop_duplicates(["event", "station", "band"])
    if len(B) > a.max_records:
        B = B.iloc[np.sort(rng.choice(len(B), a.max_records, replace=False))]
    B = B.reset_index(drop=True)
    w, d = zip(*[window(inst, r, P_I) for r in B.row])
    B = predict(models, B, list(w), d, "instwave")
    w, d = zip(*[window(aq, r, P_A) for r in B.row_aq])
    B = predict(models, B, list(w), d, "aqwave")
    B["label_diff"] = B.mag_aq - B.mag
    B["logamp_diff"] = B.logamp_aqwave - B.logamp_instwave
    for m in models:
        B[f"{m}_wave_effect"] = B[f"{m}_aqwave"] - B[f"{m}_instwave"]
    B["model_gap_instwave"] = B.aq_instwave - B.inst_instwave
    B["model_gap_aqwave"] = B.aq_aqwave - B.inst_aqwave
    B.to_csv(a.out / "same_event_records.csv", index=False)
    B["sensor"] = np.where(B.band.isin(ACCEL), "accelerometer", "velocity")
    rB = report(B, "sensor", ["label_diff", "logamp_diff", "aq_wave_effect", "inst_wave_effect", "model_gap_instwave", "model_gap_aqwave"])
    rB.to_csv(a.out / "same_event_summary.csv", index=False)
    print(rB.round(3).to_string(index=False), flush=True)

    # ---- C: each model on the other's held-out events
    res = []
    for name, ds, m, pc in (("AQ2009GM", aq, ma, P_A), ("InstanceGM", inst, mi, P_I)):
        t = m[(m.split == "test") & (m.mag_type.str.upper() == "ML")].copy()
        t["sensor"] = np.where(t.band.isin(ACCEL), "accelerometer", "velocity")
        t["laquila2009"] = (t.origin >= ma.origin.min()) & (t.origin <= ma.origin.max())
        t = t.iloc[np.sort(rng.choice(len(t), min(len(t), 2 * a.max_records), replace=False))].reset_index(drop=True)
        w, d = zip(*[window(ds, r, pc) for r in t.row])
        t = predict(models, t, list(w), d, "x")
        t["dataset"] = name
        for q in models:
            t[f"{q}_bias"] = t[f"{q}_x"] - t.mag
        res.append(t)
    C = pd.concat(res)
    C.to_csv(a.out / "cross.csv", index=False)
    C["mbin"] = pd.cut(C.mag, [-2, 1, 2, 3, 8]).astype(str)
    rC = pd.concat([report(C, by, ["aq_bias", "inst_bias"]) for by in (["dataset", "sensor"], ["dataset", "mbin"])])
    rC.to_csv(a.out / "cross_summary.csv", index=False)
    print("C cross dataset\n" + rC.round(3).to_string(index=False))
    print("DIAGNOSIS_DONE")


if __name__ == "__main__":
    main()
