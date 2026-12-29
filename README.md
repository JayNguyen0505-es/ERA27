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
- **Bias in a new region.** Both models are biased in every test sequence (0.12 to 0.63 magnitude units),
  with opposite signs for the two models. The bias comes from the magnitude scale of the training catalogue.
- **About 20–30 local events are enough** to restore a coverage of 93–96% in most sequences.
- **Online calibration** (an exponentially weighted bias and adaptive conformal inference, updated after
  each event) keeps the coverage between 94% and 96% in all 12 model and region combinations, with intervals
  up to 65% narrower than a single calibration on the first 30 events.
- **Fine-tuning** the model on 30 local events is not more accurate than subtracting their mean error.
- **Shaking estimates.** Without local calibration, about 10% of the PGA exceedance estimates in central Italy
  miss a hazard that the catalogue magnitude would have signalled; after calibration on 30 events, 0.06% or less.

Details: [`report/main.tex`](report/main.tex) (full report),
[`results/phase2/`](results/phase2) (result tables), [`docs/METHOD.md`](docs/METHOD.md) (method and code map).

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
│   └── online_study.py           static vs online calibration along a sequence
├── shaking/
│   └── magnitude_to_shaking.py   magnitude interval -> BSSA14 -> probability of PGA exceedance
├── scripts/dgx/                  environment setup and job queues for the NVIDIA DGX Spark
│   ├── guard.sh                  runs one job with a memory check and a single-GPU lock
│   ├── run_phase2.sh             new regions, station tables, fine-tuning
│   └── run_phase3.sh             all calibration studies
├── results/                      result tables, figures and summaries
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

`magnitude/e2e_fetch.py` downloads each region into `data/e2e/<region>/`; SeisBench downloads the training
datasets into `~/.seisbench`. See [`docs/data_sources.md`](docs/data_sources.md) for the exact requests and
the citations each agency requires.

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -r magnitude/requirements.txt
```

The BSSA14 step needs OpenQuake (`pip install --no-deps openquake.engine`, then the packages it reports as
missing). On Linux ARM machines its geospatial dependencies may be unavailable; the step then runs on another
machine from the exported interval tables.

## Tests

```
python -m unittest discover -s magnitude/tests
python -m unittest discover -s shaking/tests
python magnitude/e2e_selftest.py
```

## Running the experiments

One region, end to end:

```
python magnitude/e2e_fetch.py --region ridgecrest
python magnitude/train_magnitude.py --dataset AQ2009GM --epochs 40 --device cuda --out magnitude/outputs/magnitude/AQ2009GM_gauss
python magnitude/e2e_magnitudes.py --run data/e2e/ridgecrest --magnitude-model magnitude/outputs/magnitude/AQ2009GM_gauss/model.pt --loc-source ref --p-source analyst --out magnitude/outputs/station/ridgecrest
python magnitude/prep_tables.py --src magnitude/outputs/station/ridgecrest --out-prefix magnitude/outputs/tables/ridgecrest
python magnitude/calibration_study.py --cal magnitude/outputs/magnitude/AQ2009GM_gauss/dev_predictions.csv --test magnitude/outputs/tables/ridgecrest_dl.csv --out magnitude/outputs/calibration/ridgecrest
python magnitude/local_data_curve.py --source magnitude/outputs/magnitude/AQ2009GM_gauss/dev_predictions.csv --target magnitude/outputs/tables/ridgecrest_dl.csv --estimator dl --out magnitude/outputs/calibration/curve_ridgecrest
python magnitude/online_study.py --source magnitude/outputs/magnitude/AQ2009GM_gauss/dev_predictions.csv --target magnitude/outputs/tables/ridgecrest_dl.csv --out magnitude/outputs/calibration/online_ridgecrest
python shaking/magnitude_to_shaking.py --events magnitude/outputs/calibration/ridgecrest/events.csv.gz --out magnitude/outputs/calibration/ridgecrest/shaking
```

All regions and both models, as run for the report (on a shared GPU machine, one job at a time):

```
bash scripts/dgx/run_phase2.sh
bash scripts/dgx/run_phase3.sh
```

## Acknowledgements

Waveforms, station metadata and catalogues are provided by INGV, SCEDC and GeoNet; the training datasets are
distributed through SeisBench. Pictograms in the report figure are by Icons8.
