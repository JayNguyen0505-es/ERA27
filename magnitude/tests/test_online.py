import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calib.online import fit_kalman, track_bias, aggregate_aci, online_intervals
from online_study import event_stream, study


class OnlineTests(unittest.TestCase):
    def test_noise_and_trackers(self):
        r = np.random.default_rng(0).normal(size=100)
        self.assertTrue(all(v>0 for v in fit_kalman(r)))
        for name in ('static','mean','ewma','kalman'):
            a = track_bias([2,3,4],[0,1],name)
            b = track_bias([2,300,400],[0,1],name)
            np.testing.assert_allclose(a[:2],b[:2])
            self.assertEqual(a[0],.5)
        with self.assertRaises(ValueError):
            fit_kalman([1])
        with self.assertRaises(ValueError):
            track_bias([1],[], 'mean')

    def test_width_causality(self):
        rng = np.random.default_rng(2)
        r = rng.normal(size=100)
        for width in ('static','aci','agaci'):
            a = online_intervals(r,r[:40],20,'ewma',width)
            changed = r.copy()
            changed[60:] += 100
            b = online_intervals(changed,r[:40],20,'ewma',width)
            for x,y in zip(a,b):
                np.testing.assert_allclose(x[:41],y[:41])
        self.assertEqual(len(aggregate_aci(r,np.abs(r))),100)
        with self.assertRaises(ValueError):
            online_intervals(r,r,100)

    def test_study(self):
        table = pd.DataFrame(dict(event_id=np.repeat(np.arange(80),2).astype(str),
            station=['A','B']*80,time=np.repeat(np.arange(80),2),m_true=2.,
            m_pred=np.random.default_rng(0).normal(2,.2,160),sd=.1))
        stream = event_stream(table,['2','all'])
        self.assertEqual(len(stream),160)
        events, summary = study(table,table,['2','all'],20)
        self.assertEqual(len(summary),20)
        self.assertEqual(len(events),1200)
        self.assertTrue(summary.coverage.between(0,1).all())
        baseline = events[events.method == 'static_static'].set_index(['k','event_id'])
        guarded = events[events.method == 'ewma_aci_envelope'].set_index(['k','event_id'])
        self.assertTrue((guarded.lo <= baseline.lo).all())
        self.assertTrue((guarded.hi >= baseline.hi).all())
