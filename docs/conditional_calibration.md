# Quality-conditioned calibration

`run_study` includes `cond_norm`, `cond_cqr`, and `cond_mondrian` on exactly the
same station subsets as the existing methods. Features use station predictions,
station count, SNR median/minimum, prediction standard deviation and MAD,
azimuthal gap, hypocentral distance minimum/median, mean station uncertainty,
and HN fraction when channel metadata identifies it. Missing optional features
are omitted; missing entries are supported by histogram gradient boosting.
`local_data_curve` retains these optional station-table columns.

The calibration event IDs are shuffled with the study seed. Half train a bias
and width models; the rest calibrate them. Normalized conformal fits absolute
bias-corrected residuals. CQR fits lower/upper signed residual quantiles and
conformalizes the residual bounds before inverting them into magnitude bounds.
Mondrian uses k, dropout mode and SNR terciles fixed on the training half, with a
separate missing-SNR group. Models use equal total training weight per event.

At least `max(40, 2*ceil(1/alpha))` distinct eligible calibration events are needed
to fit width models. Below that threshold all three methods use constant
bias-corrected widths per k/mode. Their widths are at least both the usual
bias-corrected conformal width and `q(|m_hat - m_true|) + |estimated_bias|`.
This enlargement contains a conformal interval with the fixed zero-bias centre
and avoids using a bias fitted on the scoring events to justify coverage.
It is a conservative variant of the constant Mondrian fallback. At 95%, fewer
than 19 scoring events yield an infinite width, even if many subsets exist.

For every k/mode (and quality bin for Mondrian), scores are maximized over
subsets within each scoring event. The finite-sample conformal order statistic
is then computed across events, not correlated subset rows. This provides
simultaneous coverage of the generated subsets in each such group under
exchangeable events and identical calibration/test subset generation. Sparse
or unseen cells return infinite intervals; they do not borrow a pooled quantile
that would fail to guarantee group coverage. CQR corrections are floored at
zero to preserve ordered bounds. Bounds and models never use test labels.
These guarantees do not assert empirical 95% coverage under temporal drift or
arbitrary distribution shift, and do not guarantee each realized finite test
sample has nominal coverage.

`ConditionalIntervals(shared_variance=True)` additionally consumes `v_shared`.
That feature must come from a model fixed independently of scoring labels
(e.g. fit on an external source). It is disabled in the default study because
the existing shared-error model is fitted on the entire calibration set.

`calibration_study.py` writes `summary_conditional.csv` with coverage, width,
score and worst-tercile coverage for SNR, uncorrected predicted magnitude and
inter-station spread, by method/k/mode. Tercile boundaries use distinct test
subsets without labels, shared across methods. Ties are not split; missing
values form their own reported group. A constant feature may have fewer than
three groups. `frac_infinite` must be checked: the existing summary convention
computes mean widths/scores on finite intervals only. An infinite interval is
not evidence of improved interval score.

Curve output includes `frac_infinite` alongside coverage, width and score.
Repeated subset features are cached by the complete station data and subset
positions; shared-error variances are refreshed for each calibration fit.
Multiprocessing uses `spawn` to avoid OpenMP deadlocks after sklearn fitting.
