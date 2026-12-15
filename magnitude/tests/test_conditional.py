"""Independent-event heteroscedastic calibration and leakage regressions."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calib.conditional import ConditionalIntervals, event_features, event_quantile, station_feature_arrays
from calib.metrics import conditional_summary
from calib.study import run_study
from calib.io import from_train_predictions
from local_data_curve import _load_region, METRICS
import tempfile


def rows(n=1600, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    error = rng.normal(size=n) * (0.04 + 0.8*x)
    return pd.DataFrame(dict(event_id=[f'e{i}' for i in range(n)], k='all', mode='all',
                             m_naive=np.ones(n), m_true=1-error, snr_median=x,
                             spread=x, n_sta=5))


class ConditionalTests(unittest.TestCase):
    def test_features_nan_safe_and_label_free(self):
        stations = pd.DataFrame(dict(m_pred=[1., 3., 2.], snr=[np.nan, 3, 9],
                                    azimuth=[350, 10, np.nan], hyp_km=[2, 4, 6],
                                    sd=[.1, .2, .3], channel=['HNZ', 'HHZ', 'HNN']))
        f = event_features(stations, 2, .08)
        arrays = station_feature_arrays(stations)
        self.assertEqual(f, event_features(arrays, 2, .08))
        self.assertEqual(event_features(stations.iloc[:2], 2), event_features(arrays, 2, positions=np.array([0, 1])))
        self.assertEqual(f['snr_median'], 6)
        self.assertEqual(f['snr_min'], 3)
        self.assertEqual(f['azimuth_gap'], 340)
        self.assertEqual(f['mad'], 1)
        self.assertEqual(f['distance_median'], 4)
        self.assertAlmostEqual(f['hn_fraction'], 2/3)
        self.assertAlmostEqual(f['sd_mean'], .2)
        self.assertEqual(f['v_shared'], .08)
        stations['m_true'] = 999
        self.assertEqual(f, event_features(stations, 2, .08))
        f = event_features(stations[['m_pred']], 2)
        self.assertNotIn('snr_median', f)
        self.assertNotIn('sd_mean', f)
        self.assertTrue(np.isnan(event_features(stations.assign(snr=np.nan), 2)['snr_min']))

    def test_event_quantile_does_not_count_duplicates(self):
        r = rows(10)
        self.assertTrue(np.isinf(event_quantile(r, np.arange(10), .05)))
        r = pd.concat([r]*10, ignore_index=True)
        self.assertTrue(np.isinf(event_quantile(r, np.tile(np.arange(10), 10), .05)))
        r = rows(20)
        self.assertEqual(event_quantile(r, np.arange(20), .05), 19)

    def test_width_tracks_quality_and_covers(self):
        fit = ConditionalIntervals().fit(rows())
        test = rows(4000, 21)
        self.assertFalse(fit.fallback)
        self.assertFalse(set(fit.cal.event_id) == set(rows().event_id))
        for method in ('cond_norm', 'cond_cqr', 'cond_mondrian'):
            lo, hi = fit.predict(test, method)
            self.assertGreater(np.mean((test.m_true >= lo) & (test.m_true <= hi)), .93, method)
            width = hi-lo
            self.assertGreater(width[test.snr_median > .8].mean(), 1.5*width[test.snr_median < .2].mean(), method)
            self.assertTrue((hi >= lo).all())
        missing = test.drop(columns=['snr_median', 'spread'])
        for method in ('cond_norm', 'cond_cqr', 'cond_mondrian'):
            lo, hi = fit.predict(missing, method)
            self.assertTrue((lo <= hi).all())
        a, b = fit.bounds(test)
        self.assertTrue((a <= b).all())
        self.assertEqual(set(fit.bins(pd.DataFrame(index=[0]))), {-1})
        with self.assertRaises(ValueError):
            fit.predict(test, 'invalid')

    def test_small_calibration_and_unseen_cells(self):
        test = rows(100, 12)
        for n in (10, 30):
            fit = ConditionalIntervals().fit(rows(n))
            self.assertTrue(fit.fallback)
            lo, hi = fit.predict(test, 'cond_norm')
            if n == 10:
                self.assertTrue(np.isinf(hi).all())
            else:
                self.assertTrue(np.isfinite(hi).all())
                q = event_quantile(rows(n), np.abs(rows(n).m_naive-rows(n).m_true), .05)
                self.assertTrue((lo <= test.m_naive-q).all())
                self.assertTrue((hi >= test.m_naive+q).all())
        fit = ConditionalIntervals().fit(rows())
        lo, hi = fit.predict(test.assign(k='unseen'), 'cond_cqr')
        self.assertTrue(np.isinf(hi).all())

    def test_no_label_leakage_or_replication_inflation(self):
        r = rows(100)
        fit = ConditionalIntervals().fit(r)
        changed = r.copy()
        changed.loc[changed.event_id.isin(fit.cal.event_id), 'm_true'] += 5
        other = ConditionalIntervals().fit(changed)
        self.assertEqual(fit.bias, other.bias)
        np.testing.assert_equal(fit.scale.predict(r[fit.features]), other.scale.predict(r[fit.features]))
        repeated = pd.concat([rows(10)]*20, ignore_index=True)
        self.assertTrue(ConditionalIntervals().fit(repeated).fallback)

    def test_conditional_metrics(self):
        r = rows(90).assign(method='x', rep=0, m_hat=1, lo=.8, hi=1.2)
        result = conditional_summary(r)
        self.assertEqual(set(result.feature), {'snr_median', 'm_hat', 'spread'})
        self.assertTrue(result.worst_tercile_coverage.between(0, 1).all())
        self.assertTrue(np.allclose(result.mean_width, .4))
        self.assertTrue(conditional_summary(r.drop(columns=['snr_median','m_naive','spread'])).empty)

    def test_study_and_prediction_io(self):
        r = rows(80)
        stations = pd.DataFrame({"event_id": np.repeat(r.event_id.to_numpy(), 3),
                                 "m_true": np.repeat(r.m_true.to_numpy(), 3),
                                 "m_pred": np.repeat(r.m_naive.to_numpy(), 3),
                                 "snr": np.repeat(r.snr_median.to_numpy(), 3),
                                 "sd": .2, "station": np.tile(['a', 'b', 'c'], 80),
                                 "azimuth": np.tile([0., 120., 240.], 80),
                                 "time": np.repeat(np.arange(80), 3)})
        events, info = run_study(stations.iloc[:180], stations.iloc[180:], ks=("all",), n_rep=1)
        self.assertFalse(info['conditional']['fallback'])
        cache, feature_cache = {}, {}
        for shift in (0., .5):
            cal = stations.iloc[:180].copy()
            cal["m_pred"] += shift
            uncached, _ = run_study(cal, stations.iloc[180:], ks=("all",), n_rep=1)
            cached, _ = run_study(cal, stations.iloc[180:], ks=("all",), n_rep=1, subset_cache=cache, feature_cache=feature_cache)
            pd.testing.assert_frame_equal(cached, uncached)
        baseline = events[events.method == 'const_mondrian_bc']
        for method in ('cond_norm', 'cond_cqr', 'cond_mondrian'):
            e = events[events.method == method]
            self.assertEqual(list(e.event_id), list(baseline.event_id))
            self.assertIn('snr_median', e)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'predictions.csv'
            pd.DataFrame(dict(source_id=['s'], m_true=[1.], m_pred=[1.2],
                              logvar=[-2.], snr=[3.], hyp_km=[8.])).to_csv(p, index=False)
            loaded = from_train_predictions(p)
            self.assertEqual(loaded.snr.iloc[0], 3.)
            self.assertEqual(loaded.hyp_km.iloc[0], 8.)

    def test_curve_loader_preserves_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'table.csv'
            rows(20).assign(estimator='dl', snr=4, hyp_km=10).to_csv(p, index=False)
            loaded = _load_region([p], 'dl', 'target')
            self.assertIn('frac_infinite', METRICS)
            self.assertIn('snr', loaded)
            self.assertIn('hyp_km', loaded)
            self.assertTrue(loaded.event_id.str.startswith('target:').all())

if __name__ == '__main__':
    unittest.main()
