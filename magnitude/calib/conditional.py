"""Quality-dependent split conformal intervals.

At least 40 distinct events are needed: half train bias/width/bin boundaries,
half calibrate. Calibration uses event maxima within each k/mode, never treats
repeated subsets as independent. Coverage is finite-sample under exchangeable
events and the same subset mechanism, not under arbitrary temporal drift.
Small sets use constant Mondrian widths enlarged to contain a zero-bias
conformal interval (so estimating bias on those same events cannot break it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .conformal import conformal_quantile

MIN_EVENTS = 40
FEATURES = ("n_sta", "snr_median", "snr_min", "spread", "mad", "m_naive",
            "azimuth_gap", "distance_min", "distance_median", "sd_mean", "hn_fraction")


def station_feature_arrays(stations):
    """Convert optional station metadata once, before drawing many subsets."""
    out = {}
    for col in ("m_pred", "snr", "sd", "azimuth", "hyp_km", "hypocentral_distance", "dist_km"):
        if col in stations:
            out[col] = pd.to_numeric(stations[col], errors="coerce").to_numpy(float)
    for col in ("channel", "estimator"):
        if col in stations:
            hn = stations[col].astype(str).str.contains("HN", case=False).to_numpy(float)
            if col == "channel" or hn.any():
                out["hn"] = hn
                break
    return out


def event_features(stations, m_hat, shared_variance=None, positions=None):
    """Label-free subset features; unavailable optional quantities are omitted.

    Accepts a station frame or preconverted arrays plus subset positions.
    """
    if isinstance(stations, pd.DataFrame):
        stations = station_feature_arrays(stations)
    if positions is not None:
        stations = {col: values[positions] for col, values in stations.items()}
    mu = stations["m_pred"]
    n = len(mu)
    mu = mu[np.isfinite(mu)]
    out = {"n_sta": n, "m_naive": float(m_hat),
           "spread": float(np.std(mu)) if len(mu) else np.nan,
           "mad": float(np.median(np.abs(mu - np.median(mu)))) if len(mu) else np.nan}
    for col, names, funcs in (("snr", ("snr_median", "snr_min"), (np.median, np.min)),
                              ("sd", ("sd_mean",), (np.mean,)),
                              ("azimuth", ("azimuth_gap",), (None,))):
        if col not in stations:
            continue
        x = stations[col]
        x = x[np.isfinite(x)]
        for name, func in zip(names, funcs):
            out[name] = (float(np.max(np.diff(np.r_[np.sort(x % 360), np.min(x % 360) + 360])))
                         if col == "azimuth" and len(x) else
                         float(func(x)) if len(x) else np.nan)
    for col in ("hyp_km", "hypocentral_distance", "dist_km"):
        if col in stations:
            x = stations[col]
            x = x[np.isfinite(x)]
            out.update(distance_min=float(np.min(x)) if len(x) else np.nan,
                       distance_median=float(np.median(x)) if len(x) else np.nan)
            break
    if "hn" in stations:
        out["hn_fraction"] = float(np.mean(stations["hn"]))
    if shared_variance is not None:
        out["v_shared"] = float(shared_variance)
    return out


def event_quantile(rows, scores, alpha):
    """Finite-sample quantile of one maximum score per independent event."""
    return conformal_quantile(pd.Series(np.asarray(scores), index=rows.index).groupby(rows.event_id).max(), alpha)


class ConditionalIntervals:
    """Fit normalized, CQR and k x SNR-tercile intervals on identical event splits."""

    def __init__(self, alpha=0.05, seed=0, shared_variance=False):
        self.alpha, self.seed, self.shared_variance = alpha, seed, shared_variance

    def fit(self, rows):
        ids = np.asarray(rows.event_id.unique(), dtype=object).copy()
        np.random.default_rng(self.seed).shuffle(ids)
        self.fallback = len(ids) < max(MIN_EVENTS, 2 * int(np.ceil(1 / self.alpha)))
        self.features = [f for f in (*FEATURES, *(("v_shared",) if self.shared_variance else ()))
                         if f in rows and rows[f].notna().any()]
        if self.fallback:
            self.bias = float((rows.m_naive - rows.m_true).groupby(rows.event_id).mean().mean())
            self.cal = rows.copy()
            self.raw = np.abs(rows.m_naive - rows.m_true)
            self.residual = np.abs(rows.m_naive - self.bias - rows.m_true)
            return self
        train = rows[rows.event_id.isin(ids[:len(ids)//2])]
        self.cal = rows[~rows.event_id.isin(ids[:len(ids)//2])].copy()
        self.bias = float((train.m_naive - train.m_true).groupby(train.event_id).mean().mean())
        residual = train.m_naive - self.bias - train.m_true
        # Equal total training weight per event, regardless of eligible subset counts.
        weight = 1 / train.groupby("event_id").event_id.transform("size").to_numpy()
        opts = dict(max_iter=80, max_leaf_nodes=7, min_samples_leaf=10,
                    l2_regularization=1, random_state=self.seed, early_stopping=False)
        self.scale = HistGradientBoostingRegressor(loss="squared_error", **opts).fit(
            train[self.features], np.abs(residual), sample_weight=weight)
        self.lower = HistGradientBoostingRegressor(loss="quantile", quantile=self.alpha/2, **opts).fit(
            train[self.features], residual, sample_weight=weight)
        self.upper = HistGradientBoostingRegressor(loss="quantile", quantile=1-self.alpha/2, **opts).fit(
            train[self.features], residual, sample_weight=weight)
        snr = train.get("snr_median", pd.Series(dtype=float)).dropna()
        self.edges = np.unique(np.quantile(snr, [1/3, 2/3])) if len(snr) else np.array([])
        self.cal["quality_bin"] = self.bins(self.cal)
        self.residual = self.cal.m_naive - self.bias - self.cal.m_true
        scale = np.maximum(self.scale.predict(self.cal[self.features]), 1e-3)
        low, high = self.bounds(self.cal)
        self.scores = {"cond_norm": np.abs(self.residual) / scale,
                       "cond_cqr": np.maximum(low - self.residual, self.residual - high),
                       "cond_mondrian": np.abs(self.residual)}
        return self

    def bins(self, rows):
        """Terciles fixed from training features, with a separate missing-SNR group."""
        snr = rows.get("snr_median", pd.Series(np.nan, index=rows.index)).to_numpy(float)
        return np.where(np.isfinite(snr), np.searchsorted(self.edges, snr, side="right"), -1)

    def bounds(self, rows):
        """Ordered conditional residual quantiles, even if fitted quantiles cross."""
        a, b = self.lower.predict(rows.reindex(columns=self.features)), self.upper.predict(rows.reindex(columns=self.features))
        return np.minimum(a, b), np.maximum(a, b)

    def predict(self, rows, method):
        """Return lo/hi; sparse or unseen cells use infinity, never a pooled downgrade."""
        if method not in ("cond_norm", "cond_cqr", "cond_mondrian"):
            raise ValueError(method)
        centre = rows.m_naive.to_numpy() - self.bias
        lo, hi = np.full(len(rows), -np.inf), np.full(len(rows), np.inf)
        bins = self.bins(rows) if not self.fallback else np.zeros(len(rows))
        for (k, mode), positions in rows.groupby(["k", "mode"]).indices.items():
            mask = (self.cal.k == k) & (self.cal["mode"] == mode)
            c = self.cal[mask]
            if self.fallback:
                q = max(event_quantile(c, self.residual[mask], self.alpha),
                        event_quantile(c, self.raw[mask], self.alpha) + abs(self.bias))
                lo[positions], hi[positions] = centre[positions] - q, centre[positions] + q
                continue
            for quality in np.unique(bins[positions]):
                p = positions[bins[positions] == quality] if method == "cond_mondrian" else positions
                cmask = mask & (self.cal.quality_bin == quality) if method == "cond_mondrian" else mask
                q = event_quantile(self.cal[cmask], self.scores[method][cmask], self.alpha)
                if method == "cond_norm":
                    half = q * np.maximum(self.scale.predict(rows.iloc[p].reindex(columns=self.features)), 1e-3)
                    lo[p], hi[p] = centre[p] - half, centre[p] + half
                elif method == "cond_cqr":
                    low, high = self.bounds(rows.iloc[p])
                    # residual = prediction - bias - truth, hence invert residual bounds.
                    q = max(q, 0.0)
                    lo[p], hi[p] = centre[p] - high - q, centre[p] - low + q
                else:
                    lo[p], hi[p] = centre[p] - q, centre[p] + q
                if method != "cond_mondrian":
                    break
        return lo, hi
