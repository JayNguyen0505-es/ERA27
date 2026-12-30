# Earthquake magnitude uncertainty under sparse networks and regional transfer

Automatic earthquake monitoring reports a magnitude with an uncertainty, for example *M* 3.2 ± 0.1.
This repository tests whether such intervals can be trusted when only a few stations record an event,
and when a magnitude model is used in a region it was not trained on. It also measures how many local
events are needed to calibrate the intervals in a new network.

The work covers two parts of the USTH ERA project (VAST-Earthquake 4.0): item 5.1.1 (from waveforms to
event magnitudes) and a downstream check for item 5.1.2 (ground-shaking estimates).

## Main results

All results use public data: two deep-learning magnitude models trained on Italian datasets, and seven
test sequences from Italy, California and New Zealand, each recorded by 20 stations.

- **Overconfidence grows with the number of stations.** When station errors are treated as independent,
  the nominal 95% interval contains the catalogue magnitude for 91% of the events with 2 stations, but for
  only 53% with all stations. About two thirds of the error is shared by all stations of an event.
- **Bias in a new region.** One model is too low in every test set (0.20 to 0.63 units), the other too high (0.12 to
  0.28). On events common to both training datasets, the catalogue labels differ by 0.33 units, which explains much of
  the first bias in Italy. The second is consistent with predictions compressed toward the middle of the magnitude range,
  but most of it remains unexplained. On the same velocity records, our waveform processing changes the predictions by only about 0.01 units.
- **About 30 local events are a minimum, not a guarantee.** With all stations, coverage is at least 93% in 11 of 12
  model and test-set combinations, but the intervals are wide because the width is then the largest calibration error.
- **Updating with recent events works.** Recomputing the bias and width from the 100 most recent events keeps the
  coverage between 94% and 96% in all 12 combinations. Adaptive conformal inference does not improve on this simple rule.
- **Straight-line correction.** Fitting a line instead of a constant shift on the last 100 events lowers
  the event MAE from 0.137 to 0.117 (paired 95% interval of the change: -0.022 to -0.017) and the bias of the largest 10% of events from -0.19 to -0.06.
  On three confirmation sequences (criterion fixed beforehand), the line had a lower MAE in 5 of 6 cases, with a mean
  coverage of 95.4%. The gain came almost entirely from the InstanceGM model.
- **Fine-tuning vs a bias shift.** Neither is consistently better with 30 local events; with 100, fine-tuning is
  slightly better on average (event MAE 0.139 vs 0.147, three seeds).
- **Shaking estimates.** Without local calibration, the AQ2009GM model misses a hazard that the catalogue magnitude would
  have signalled in up to 18% of cases (Kawerau) and 10% in central Italy. With a shift fitted on the last 100 events,
  this falls to 0.5% or less in all seven test sets.

## Repository structure

```
ERA27/
├── magnitude/                    waveforms -> station and event magnitudes -> calibrated intervals
│   ├── dl/                       deep-learning magnitude model (MagNet-style), pickers, SeisBench data loading
│   ├── e2e/                      FDSN download, end-to-end pipeline, Wood-Anderson local magnitude, scoring
│   ├── loc/                      phase association and location
│   ├── calib/                    interval methods
│   │   ├── aggregate.py          event magnitude, shared event error (maximum likelihood), station corrections
│   │   ├── conformal.py          split, Mondrian and adaptive conformal prediction
│   │   ├── conditional.py        quality-dependent intervals (normalised conformal, CQR)
│   │   ├── online.py             online bias tracking (EWMA, Kalman) and ACI widths
│   │   ├── dropout.py            station subsets: random or one-sided
│   │   └── metrics.py            coverage, width, interval score, bootstrap confidence intervals
│   ├── config/regions.json       test regions: bounding boxes, dates, providers, velocity models
│   ├── tests/                    unit and integration tests
│   ├── train_magnitude.py        train a magnitude model (AQ2009GM, InstanceGM)
│   ├── finetune_magnitude.py     fine-tune a trained model on N local events
│   ├── e2e_fetch.py              download catalogue, stations and continuous waveforms for a region
│   ├── e2e_run.py                full chain: picking -> association -> location -> magnitudes
│   ├── e2e_selftest.py           offline end-to-end test on synthetic data
│   ├── e2e_magnitudes.py         station magnitudes (ML and DL) for every catalogue event
│   ├── ablation_summary.py       compare catalogue vs automatic location and P picks
│   ├── prep_tables.py            keep one magnitude type, split tables by estimator
│   ├── calibration_study.py      compare interval methods by number of stations k
│   ├── local_data_curve.py       coverage against the number of local calibration events
│   ├── online_study.py           static vs online calibration along a sequence
│   ├── online_ablation.py        fixed, rolling and adaptive calibration on the same events
│   ├── window_study.py           window size, label delay, straight-line correction
│   ├── bias_diagnosis.py         causes of the bias: processing, catalogue labels, model transfer
│   └── finetune_seed_summary.py  bias shift vs fine-tuning over three seeds
├── shaking/
│   └── magnitude_to_shaking.py   magnitude interval -> BSSA14 -> probability of PGA exceedance
├── scripts/dgx/                  environment setup and job queues for the NVIDIA DGX Spark
│   ├── guard.sh                  runs one job with a memory check and a single-GPU lock
│   ├── run_phase2.sh             new regions, station tables, fine-tuning
│   ├── run_phase3.sh             all calibration studies
│   ├── run_instance_units.sh     InstanceGM results with corrected accelerometer units
│   └── run_review.sh             bias diagnosis, fine-tuning seeds
├── results/                      result tables, figures and summaries
│   ├── review/                   corrected InstanceGM results, bias tests, updated calibrations (used in the report)
│   ├── phase2/                   calibration by k, online study, fine-tuning comparison (CSV)
│   └── make_report_figures.py    figures of the report
├── report/                       LaTeX report and its figures
└── docs/
    ├── METHOD.md                 method and code map
    ├── data_sources.md           data sources, service URLs, required citations
    └── conditional_calibration.md
```

## Data

All data are public and are not stored in this repository.

| Dataset | Use | Source |
|---|---|---|
| AQ2009GM (2009 L'Aquila aftershocks, 1.26 M records) | train magnitude model 1 | [SeisBench](https://seisbench.readthedocs.io/en/stable/pages/benchmark_datasets.html) |
| InstanceGM (Italy 2005–2020, 1.15 M records) | train magnitude model 2 | SeisBench |
| Central Italy, 15–17 Nov 2016 (also accelerometers only) | test | [INGV FDSN](https://webservices.ingv.it/) |
| Marche, 9–11 Nov 2022; Marradi, 18–21 Sep 2023 | test | INGV FDSN |
| Ridgecrest, 15–17 Jul 2019; Calipatria, 5–8 Jun 2021 | test | [SCEDC FDSN](https://service.scedc.caltech.edu/) |
| Kawerau, 18–21 Mar 2023 (MLv labels) | test | [GeoNet FDSN](https://www.geonet.org.nz/data/access/FDSN) |
| Parma, 7–10 Feb 2024; Lamont, 7–10 Aug 2024; Taupo, 30 Nov–3 Dec 2022 (MLv labels) | confirmation | INGV; SCEDC; GeoNet |

`magnitude/e2e_fetch.py` downloads each region into `data/e2e/<region>/`; SeisBench downloads the training
datasets into `~/.seisbench`. See [`docs/data_sources.md`](docs/data_sources.md) for the exact requests and
the citations each agency requires.
