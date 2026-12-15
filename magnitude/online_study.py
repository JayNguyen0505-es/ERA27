"""Evaluate causal regional recalibration; labels arrive after each prediction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from calib.aggregate import ivw
from calib.dropout import events_from_table, subsets
from calib.io import load_table
from calib.online import online_intervals
from calib.metrics import interval_score


def event_stream(table, ks, seed=0):
    rows = []
    for e, k, mode, _, pos in subsets(events_from_table(table), ks, seed=seed):
        mean, _ = ivw(e.mu[pos], e.sd[pos])
        rows.append(dict(event_id=e.event_id, time=e.time, k=str(k), mode=mode,
                         m_true=e.m_true, m_pred=mean))
    return pd.DataFrame(rows)


def study(source, target, ks=('2','3','5','10','all'), n=30, window=50, seed=0):
    src, dst = event_stream(source, ks, seed), event_stream(target, ks, seed)
    outputs, summaries = [], []
    for (k, mode), g in dst.groupby(['k','mode']):
        g = g.sort_values(['time','event_id']).reset_index(drop=True)
        s = src[(src.k == k) & (src['mode'] == mode)]
        if len(g) <= n or len(s) < 3:
            continue
        residual = (g.m_pred-g.m_true).to_numpy()
        source_r = (s.m_pred-s.m_true).to_numpy()
        static_bias, static_half = online_intervals(residual, source_r, n, 'static', 'static')
        static_centre = g.m_pred.to_numpy()[n:] - static_bias
        for tracker, width in [('static','static')] + [(t,w) for t in ('mean','ewma','kalman') for w in ('aci','agaci','aci_envelope')]:
            bias, half = online_intervals(residual, source_r, n, tracker, width.removesuffix('_envelope'))
            result = g.iloc[n:].copy().reset_index(drop=True)
            result['method'] = tracker + '_' + width
            result['bias'] = bias
            result['m_hat'] = result.m_pred-bias
            result['lo'], result['hi'] = result.m_hat-half, result.m_hat+half
            if width.endswith('_envelope'):
                # Conservative guard: retain the static interval as the stream adapts.
                result['lo'] = np.minimum(result.lo, static_centre-static_half)
                result['hi'] = np.maximum(result.hi, static_centre+static_half)
            result['covered'] = result.m_true.between(result.lo,result.hi)
            result['width'] = result.hi-result.lo
            result['interval_score'] = interval_score(result.lo,result.hi,result.m_true)
            result['rolling_coverage'] = result.covered.rolling(window,min_periods=1).mean()
            # Last half of original stream, common to every method.
            tail = result[result.index+n >= len(g)//2]
            summaries.append(dict(k=k, mode=mode, method=tracker+'_'+width, n_events=len(result),
                coverage=result.covered.mean(), mean_width=result.width.mean(),
                interval_score=result.interval_score.mean(), last_half_coverage=tail.covered.mean(),
                last_half_width=tail.width.mean(), frac_infinite=np.isinf(half).mean()))
            outputs.append(result)
    if not outputs:
        raise ValueError('no eligible event streams')
    return pd.concat(outputs,ignore_index=True), pd.DataFrame(summaries)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--target', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--n', type=int, default=30)
    p.add_argument('--window', type=int, default=50)
    p.add_argument('--ks', nargs='+', default=['2','3','5','10','all'])
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    if a.window < 1:
        p.error('--window must be positive')
    events, summary = study(load_table(a.source,'dl'),load_table(a.target,'dl'),a.ks,a.n,a.window,a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    events.to_csv(a.out/'events.csv',index=False)
    summary.to_csv(a.out/'summary.csv',index=False)


if __name__ == '__main__':
    main()
