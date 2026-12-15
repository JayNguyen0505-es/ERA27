"""Causal bias tracking and pinball-weighted aggregation of ACI experts.

Every interval is emitted before its label is used. Expert losses are evaluated
at the previous quantiles; no target labels select hyperparameters.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from .conformal import adaptive_conformal, conformal_quantile


def fit_kalman(residuals):
    """Fit source noise once per identical ordered residual stream."""
    return _fit_kalman(tuple(np.asarray(residuals, float)))


@lru_cache(maxsize=32)
def _fit_kalman(residuals):
    """Fit random-walk process/observation variances by source innovation likelihood."""
    r = np.asarray(residuals, float)
    if len(r) < 3 or not np.isfinite(r).all():
        raise ValueError('need at least three finite source residuals')
    def objective(logvars):
        q, v = np.exp(logvars)
        mean, p, loss = r[0], v, 0.0
        for y in r[1:]:
            p += q
            s = p + v
            loss += np.log(s) + (y - mean)**2 / s
            gain = p / s
            mean += gain * (y - mean)
            p *= 1 - gain
        return loss
    var = max(float(np.var(r)), 1e-6)
    fit = minimize(objective, np.log([var * .01, var]), bounds=[(-20, 3)] * 2)
    if not fit.success:
        raise ValueError(f'Kalman noise fit failed: {fit.message}')
    return tuple(np.exp(fit.x))


def track_bias(residuals, initial, method='mean', half_life=20, noise=(1e-4, .04)):
    """Return bias predictions before observing each supplied residual."""
    if method not in ('static', 'mean', 'ewma', 'kalman') or half_life <= 0:
        raise ValueError('invalid tracker or half-life')
    initial = np.asarray(initial, float)
    r = np.asarray(residuals, float)
    if not len(initial) or not np.isfinite(np.r_[initial, r]).all() or min(noise) <= 0:
        raise ValueError('finite nonempty history and positive noise required')
    mean, n, p = float(initial.mean()), len(initial), noise[1] / len(initial)
    result = []
    rate = 1 - 2**(-1 / half_life)
    for y in r:
        result.append(mean)
        n += 1
        if method == 'mean':
            mean += (y - mean) / n
        elif method == 'ewma':
            mean += rate * (y - mean)
        elif method == 'kalman':
            p += noise[0]
            gain = p / (p + noise[1])
            mean += gain * (y - mean)
            p *= 1 - gain
    return np.asarray(result)


def aggregate_aci(scores, initial, alpha=.05, gammas=(.001, .005, .02, .05), window=100):
    """AgACI-style exponential pinball aggregation, with past-only expert weights.

    This is a finite-grid implementation, not the BOA algorithm in the paper.
    Infinite experts retain infinite aggregate width while they have positive weight.
    """
    if not 0 < alpha < 1 or not gammas or min(gammas) <= 0:
        raise ValueError('invalid alpha or learning rates')
    scores = np.asarray(scores, float)
    experts = np.array([adaptive_conformal(scores, alpha, g, window=window,
                                           init_scores=initial)[0] for g in gammas])
    weights = np.zeros(len(gammas))
    out = []
    scale = max(float(np.mean(initial)), 1e-6)
    for t, score in enumerate(scores):
        w = np.exp(weights - weights.max())
        w /= w.sum()
        qs = experts[:, t]
        out.append(np.inf if np.any(np.isinf(qs) & (w > 0))
                   else float(np.dot(w[np.isfinite(qs)], qs[np.isfinite(qs)])))
        # Infinite intervals have infinite upper pinball loss; bound numerical updates.
        loss = np.where(score >= qs, (1-alpha)*(score-qs), alpha*(qs-score))
        weights -= .1 * np.minimum(loss / scale, 100)
    return np.asarray(out)


def online_intervals(residuals, source, n=30, tracker='ewma', width='agaci',
                     alpha=.05, half_life=20, gamma=.005, window=100):
    """First-N static comparator or causal online intervals on remaining events."""
    r, source = np.asarray(residuals, float), np.asarray(source, float)
    if not 1 <= n < len(r) or not 0 < alpha < 1:
        raise ValueError('invalid calibration size or alpha')
    bias = track_bias(r[n:], r[:n], tracker, half_life, fit_kalman(source))
    initial = np.abs(r[:n] - r[:n].mean())
    scores = np.abs(r[n:] - bias)
    if width == 'static':
        half = np.full(len(scores), conformal_quantile(initial, alpha))
    elif width == 'aci':
        half = adaptive_conformal(scores, alpha, gamma, window=window, init_scores=initial)[0]
    elif width == 'agaci':
        half = aggregate_aci(scores, initial, alpha, window=window)
    else:
        raise ValueError('unknown width method')
    return bias, half
