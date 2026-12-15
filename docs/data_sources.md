# Regional test data sources

Verified live on **2026-12-15** with small catalogue/station requests and one
300-second, three-component waveform request per new region. No continuous
sequence was downloaded. There are now **7 configured regions: 6 public FDSN
regions and 1 local-data region**. The three additions are `marradi_2023`,
`calipatria_2021`, and `kawerau_2023`; all are outside INSTANCE's 2005–2020 window.

Times below are UTC, from midnight on the first date to midnight on the second.
Boxes are `[west, south, east, north]` in degrees. Station searches expand each
box by the configured 0.15 degrees and require Z plus two horizontal components
at one location, active throughout the window, prioritising HH, EH, then HN.
Counts are candidate stations before thinning to 20. New-region channels have
responses and sample rates of 100 or 200 Hz. Counts describe the actual service
responses, not an assertion of catalogue completeness.

| Region / agency | UTC window | Event box | Catalogue threshold and counts by preferred type | Candidate → selected stations | Analyst picks? | Services / attribution |
|---|---|---|---|---|---|---|
| `central_italy` / INGV | 2016-11-15 → 2016-11-17 | [12.75, 42.35, 13.75, 43.25] | M≥0.5: 717 = ML 706, Md 10, Mw 1 | 46 → 20 | Yes; INGV event-id requests | [INGV services](#service-urls); ISIDe + each network DOI, INGV policy below |
| `ridgecrest` / SCEDC | 2019-07-15 → 2019-07-17 | [-118.15, 35.25, -117.05, 36.25] | M≥0.5: 1,450 = l 1,442, lr 2, w 6 (text-service notation) | 23 → 20 | Yes; SCEDC arrivals | [SCEDC services](#service-urls); SCEDC + CI citations below |
| `nw_vietnam` / VAST | Local files; no public window configured | [102.9, 21.1, 104.1, 22.5] | Not publicly queryable; count/type audit pending local data | Target 20; availability unverified | Unverified | No FDSN URLs; obtain local data permission/citation before use |
| `marche_2022` / INGV | 2022-11-09 → 2022-11-11 | [12.6, 43.4, 14.1, 44.4] | M≥0.5: 298 = ML 293, Mw 4, Md 1 | 31 → 20 | Yes; INGV event-id requests | [INGV services](#service-urls); ISIDe + each network DOI |
| **`marradi_2023` / INGV** | **2023-09-18 → 2023-09-21** | **[10.8, 43.7, 12.3, 44.7]** | **M≥1: 265 = ML 259, Md 4, Mw 2** | **29 → 20** | **Yes; event 36163811 returned 795 picks, 363 usable preferred-origin P/S arrivals; dry run skips per-event enrichment** | [INGV services](#service-urls); ISIDe + each network DOI |
| **`calipatria_2021` / SCEDC** | **2021-06-05 → 2021-06-08** | **[-116.3, 32.6, -115, 33.8]** | **M≥1: 1,555 = Ml 1,542, Mw 13 (QuakeML); text service l/w** | **46 → 20** | **Yes; event 39929128 returned 37 picks and 37 usable P/S arrivals** | [SCEDC services](#service-urls); SCEDC + CI citations |
| **`kawerau_2023` / GeoNet** | **2023-03-18 → 2023-03-21** | **[175.5, -39, 177.5, -37]** | **M≥1: 676 = MLv 661, summary M 15** | **69 → 20** | **Yes; dry run returned 23,027 usable P/S arrivals; event 2023p205408 has 86 picks, 64 usable arrivals** | [GeoNet services](#service-urls); GeoNet acknowledgement and dataset citations |

For the new regions respectively, **29, 46, and 68** candidates are within
150 km of approximate sequence centres (44.06, 11.59), (33.17, -115.63), and
(-38.10, 176.67). All Marradi candidates are within 87 km, all Calipatria
candidates within 113 km; the widest Kawerau corner reaches about 153 km.
Distances use a local planar approximation; this is a count near the sequence,
not a guarantee that every event is within 150 km of every selected station.

## Magnitude scales and label filtering

INGV labels `ML` as Richter/local magnitude; keep ML and exclude Md and Mw.
The agency distinguishes these scales in its [catalogue help](https://terremoti.ingv.it/help).
The waveform ML coefficients in the benchmark remain the IASPEI/Hutton–Boore
baseline; they are not a claim of exact equivalence to every agency's ML.

SCEDC's text interface calls Wood–Anderson local magnitude `l`, revised local
magnitude `lr`, and moment magnitude `w`; QuakeML uses `Ml` for the sampled
Calipatria event. See the [SCEDC catalogue format](https://stp2.gps.caltech.edu/eq-catalogs/docs/scec_dc.html)
and [SCSN magnitude methodology](https://scedc.caltech.edu/about/BSSA_2010_Hutton_SCSN_cat.pdf).
Use the existing case-insensitive `prep_tables.py --mag-types ML` filter on
QuakeML-derived station tables, not the one-letter text labels.

GeoNet's **MLv is local magnitude measured on the vertical component with a
correction to standard ML**. Its preferred `M` is a weighted summary of magnitude
estimates and must be excluded from this experiment. These definitions are
[documented by GeoNet](https://beta.geonet.org.nz/data/supplementary/earthquake_location).
Preserve `MLv` literally and prepare this region with
`python magnitude/prep_tables.py --src <station-output> --out-prefix <tables>/kawerau_2023 --mag-types MLv`.
The default ML-only filter would otherwise discard the entire MLv subset.
Analyse the MLv transfer result separately from horizontal-component ML and
report this scale difference as a possible source of bias.

## Service URLs

All three provider names (`INGV`, `SCEDC`, `GEONET`) resolve in ObsPy 1.5.2;
no provider alias or custom URL code is required. These are the primary services
used for verification and the new entries:

| Agency | Event query | Station query (StationXML, `level=response`) | Dataselect query (MiniSEED) |
|---|---|---|---|
| INGV | https://webservices.ingv.it/fdsnws/event/1/query | https://webservices.ingv.it/fdsnws/station/1/query | https://webservices.ingv.it/fdsnws/dataselect/1/query |
| SCEDC | https://service.scedc.caltech.edu/fdsnws/event/1/query | https://service.scedc.caltech.edu/fdsnws/station/1/query | https://service.scedc.caltech.edu/fdsnws/dataselect/1/query |
| GeoNet | https://service.geonet.org.nz/fdsnws/event/1/query | https://service.geonet.org.nz/fdsnws/station/1/query | https://service.geonet.org.nz/fdsnws/dataselect/1/query |

The unchanged Ridgecrest configuration also lists USGS for catalogue fallback
(https://earthquake.usgs.gov/fdsnws/event/1/query) and IRIS for waveform fallback
(https://service.iris.edu/fdsnws/dataselect/1/query); neither fallback was needed
for the counts above. GeoNet's archive is the correct service for historical
waveforms, distinct from its near-real-time archive; see its
[FDSN guide](https://www.geonet.org.nz/data/access/FDSN).

## Licence and citations

- **INGV regions:** follow the [EIDA Italia data policy](https://eida.ingv.it/it/datapolicy)
  and the [INGV attribution rules](https://data.ingv.it/docs/implementation/).
  Cite Istituto Nazionale di Geofisica e Vulcanologia (INGV), *Italian
  Seismological Instrumental and Parametric Data-Base (ISIDe)*,
  https://doi.org/10.13127/ISIDE, with access date, and the contributing network
  DOIs from the inventory/FDSN registry. For IV: INGV, *Rete Sismica Nazionale
  (RSN)*, https://doi.org/10.13127/SD/X0FXnH7QfY. Retain CC BY attribution and
  identify derived products/changes. MN and IT, if present among selected
  stations, also require their own network citations; public access alone does
  not waive those requirements.
- **SCEDC regions:** the [citation policy](https://stp2.gps.caltech.edu/about/citation.html)
  requests SCEDC (2013), *Southern California Earthquake Center*, Caltech.Dataset,
  https://doi.org/10.7909/C3WD3xH1; and California Institute of Technology (1926),
  *Southern California Seismic Network*, https://doi.org/10.7914/SN/CI.
  The verification used only CI. Cite each additional network if a future
  fallback returns another network. The citation page supplies attribution
  requirements rather than a blanket CC licence for all hosted waveforms.
- **GeoNet:** data are free of charge for research; site content carries CC BY
  3.0 New Zealand. Follow the [GeoNet data policy](https://www.geonet.org.nz/policy)
  and the licences on the cited dataset records. Acknowledge the programme and
  sponsors NHC, Earth Sciences NZ, LINZ, NEMA and MBIE as the data source.
  Its suggested wording begins “We acknowledge the New Zealand GeoNet programme
  and its sponsors”; use the complete template on the policy page. Cite the
  earthquake catalogue https://doi.org/10.21420/0S8P-TZ38, seismic digital waveform
  dataset https://doi.org/10.21420/G19Y-9D40, and station metadata
  https://doi.org/10.21420/0VY2-C144. Preserve the disclaimer that data accuracy
  and fitness for purpose are not guaranteed.
- **NW Vietnam:** no public licence or agency citation has been established
  here; this entry is a local-data placeholder, not a newly verified public set.

## Regional velocity models

Each new config entry contains layer-top depths (km), Vp (km/s), and a source.
These are regional 1-D approximations for the benchmark, not exact reproductions
of the agencies' current location pipelines.

- **Marradi:** Chiaraluce et al. (2007), *Architecture and mechanics of an active
  low-angle normal fault: Alto Tiberina Fault, northern Apennines, Italy*,
  [doi:10.1029/2007JB005015](https://doi.org/10.1029/2007JB005015), Table 1:
  (0,4.6), (3,5.5), (5,6.0), (7,6.7), (38,7.9), Vp/Vs=1.84.
  This published Northern-Apennines model is a regional proxy transferred from
  Alto Tiberina; no Marradi-specific calibration is claimed.
- **Calipatria:** SCSN Hadley–Kanamori model, as tabulated by Hutton et al.
  (2010), Table 5, [SCEC transcription](https://strike.scec.org/scecpedia/Hadley-Kanamori):
  (0,5.5), (5.5,6.3), (16,6.7), (32,7.8), Vp/Vs=1.73.
  Salton Trough sedimentary structure and station delays are not represented.
- **Kawerau:** [GeoNet GROPE nz1dr Taupō regional table](https://www.geonet.org.nz/data/supplementary/earthquake_location_grope):
  (0,3.00), (2,5.30), (5,6.00), (15,7.40), (33,7.78), (65,7.94),
  (96.4,8.08). The code supports one Vp/Vs value, so 1.75 approximates the
  table's depth-dependent ratios (~1.71–1.79). Current catalogue locations use
  a 3-D model; this historical regional 1-D table is an explicit simplification.

## Verification and dry runs

The interpreter was `~/era-paper/.venv-mac/bin/python`. This macOS Python lacks
a default CA bundle; setting `SSL_CERT_FILE` to `certifi.where()` fixes ObsPy TLS
verification without disabling certificate checks. This is an environment
setting, not a service outage or a repository dependency change.

```sh
PY="$HOME/era-paper/.venv-mac/bin/python"
export SSL_CERT_FILE="$("$PY" -c 'import certifi; print(certifi.where())')"
"$PY" magnitude/e2e_fetch.py --region marradi_2023 --skip-waveforms --out /tmp/marradi_2023_metadata
"$PY" magnitude/e2e_fetch.py --region calipatria_2021 --skip-waveforms --out /tmp/calipatria_2021_metadata
"$PY" magnitude/e2e_fetch.py --region kawerau_2023 --skip-waveforms --out /tmp/kawerau_2023_metadata
```

`--skip-waveforms` keeps the catalogue and StationXML but does not request search
arrivals or per-event enrichment; it retains arrivals returned by default. INGV rejects search `includearrivals`; GeoNet does
not accept that parameter but returns picks/arrivals anyway. A full fetch still
performs the original enrichment for services that need it. Re-running a full
fetch, or `--only catalog` without `--skip-waveforms`, restores INGV analyst picks.
SCEDC search arrivals and GeoNet QuakeML can take several minutes to parse even
for these short windows.

| Region | Dry-run events | Selected stations | Dry-run P/S arrivals | Waveform sample (UTC start, 300 s) | Verified rate | Sample bytes → extrapolated GB for 20 × 72 h |
|---|---:|---:|---:|---|---|---|
| marradi_2023 | 265 | 20 | 0 (per-event enrichment skipped) | IV.APEC..HH?, 2023-09-18T00:00:00 | 100 Hz, all 3 components | 116,224 → 2.01 GB |
| calipatria_2021 | 1,555 | 20 | 0 (not requested) | CI.ACP..HH?, 2021-06-05T00:00:00 | 100 Hz, all 3 components | 98,304 → 1.70 GB |
| kawerau_2023 | 676 | 20 | 23,027 | NZ.ALRZ.10.EH?, 2023-03-18T00:00:00 | 100 Hz, all 3 components | 167,936 → 2.90 GB |

Estimates scale the compressed five-minute file by `20 * 72 * 12`; compression,
200 Hz channels, gaps and earthquake activity change the actual size. Budget
roughly **2–4 GB Marradi, 2–4 GB Calipatria, 3–6 GB Kawerau** plus catalogue and
inventory. The NZ sample contains many short records and gaps; full-fetch QC
must check continuity. One working station does not establish availability at
all 20 selected stations for all 72 hours. No bulk waveforms were fetched.
Machine-readable measurements, sample hashes and dry-run logs accompany this
page in `data_sources_verification.json`.

## Screened alternatives

- Campi Flegrei (2024-05-20 through 2024-05-23, [14,40.7,14.3,40.95]): live
  catalogue labels are Md, not the required predominantly ML. Not added.
- Umbertide (2023-03-09 through 2023-03-12, [12,42.8,12.8,43.8]): 121 M≥1
  events (ML 118, Mw 3), below the 150-event requirement.
- Adriatic (2021-03-27 through 2021-03-30, [14.5,41.8,16.5,43.5]): 110 M≥1
  events (ML 109, Mw 1); Etna (2021-12-23 through 2021-12-26,
  [14.6,37.4,15.5,38.2]): 83 (ML 82, Mw 1). Neither added.
- Lone Pine (2020-06-24 through 2020-06-27): 611 M≥1 events, mostly local
  magnitude, but 2020 does not satisfy the requested California post-2020 case.
- Antelope Valley (NCEDC, 2021-07-08 through 2021-07-11,
  [-120.2,38,-118.8,39.2]): 291 M≥1 events, Md 228, Ml 54, Mw 9;
  preferred labels are not predominantly ML.
- NOA Santorini 2025 / Thessaly 2021: the advertised
  `https://eida.gein.noa.gr` endpoint timed out from this host (HTTP also timed
  out); no verified counts or availability are claimed. IGN's probed event URL
  returned 404. Neither was added based solely on literature or service lists.
- Kaikōura 2016 (GeoNet): 2,045 M≥1 events, but 2,044 preferred M labels and
  only one MLv; not a suitable preferred-ML test set in this window.

Validation: `python -m unittest discover -s magnitude/tests` passed all **39 tests**
(89.192 s) after the final fetch change; `git diff --check` also passed.
