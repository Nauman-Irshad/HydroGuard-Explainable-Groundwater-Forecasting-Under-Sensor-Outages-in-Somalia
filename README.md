# HydroGuard: Explainable Groundwater Forecasting Under Sensor Outages in Somalia

**Nauman Irshad Ali Shah | Independent research prototype | December 2026**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nauman-Irshad/HydroGuard-Explainable-Groundwater-Forecasting-Under-Sensor-Outages-in-Somalia/blob/main/HydroGuard_Somalia.ipynb)

## Critical problem

During drought, groundwater monitoring stations may lose readings because of equipment failures, connectivity gaps or interrupted monitoring. Missing observations make it harder to anticipate declining water levels. HydroGuard investigates short-horizon groundwater-depth forecasts when recent sensor readings are incomplete. The intended humanitarian application is to prioritize field assessments and maintenance, not to automatically declare drought or guarantee water availability.

## Proposed approach

![Overall research workflow](assets/workflow.png)

1. Obtain and audit a station's historical observations; verify units, datum, sensor identity and missing-value flags.
2. Aggregate to daily medians, preserving missing days and observed target labels.
3. Optionally align historical NASA POWER climate covariates using a two-day availability assumption.
4. Chronologically split 60% training, 20% calibration and 20% held-out test; purge targets crossing split boundaries.
5. Simulate contiguous input-only outages: native gaps, seven-day blocks targeting 10% and fourteen-day blocks targeting 30%.
6. Build causal lag, rolling, seasonal, missingness and observation-age features.
7. Compare persistence, Ridge, standard RF, missingness-feature RF and outage-augmented RF (HydroGuard).
8. Evaluate 7-, 14- and 30-day forecasts with MAE, RMSE, R², empirical interval coverage and threshold screening metrics.
9. Use permutation importance for descriptive explainability and calibration residuals for approximate uncertainty intervals.
10. Export predictions, metrics, related work, importance, screening examples, manifest and workflow.

## Dataset sources

| Source | Purpose | Status |
| --- | --- | --- |
| [FAO SWALIM groundwater stations](https://climseries.faoswalim.org/downloads/gws) | Real groundwater level time series | Download form; inspect station metadata and verify redistribution rights |
| [Veness et al. research data and model](https://doi.org/10.5281/zenodo.6631801) | Regional research data | DOI documented in the paper; archive could not be retrieved in this run |
| [NASA POWER daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/) | Optional climate covariates | Requires verified station coordinates |
| [Synthetic test dataset](data/synthetic_groundwater.csv) | Reproducible software test only | Included: 1,150 daily rows, 1,110 observed readings, 40 missing; seed 42 |

**No real groundwater station records are included.** Direct downloads were unavailable in the execution environment; FAO requests a download form. Public access does not imply unrestricted redistribution. See [data instructions](data/README.md). The synthetic CSV is not measured data from Somalia and has no real location.

## View the executed notebook

[Open the notebook with all 18 executed cell outputs, tables and graphs](HydroGuard_Somalia.ipynb). The committed notebook defaults to the synthetic demonstration so it can run immediately; switch Cell 02 to real mode for a licensed field dataset. Outputs are synthetic software-test results, not Somalia observations.

Additional exports: [metrics](results/synthetic_metrics.csv), [permutation importance](results/synthetic_importance.csv), [screening examples](results/synthetic_screening_examples.csv), [related-work comparison](results/related_work.csv).

## Reproduce

Open the notebook in Colab and run its 18 numbered code cells in order. For a quick offline demonstration set `DATA_MODE = 'synthetic_test'` in Cell 02. For real-data mode, set `DATA_MODE = 'real'`; upload one station CSV/XLSX, inspect sensor metadata and configure Cell 02 before rerunning Cells 02–04. For local Python:

```bash
pip install -r requirements.txt
HYDROGUARD_SMOKE=1 MPLBACKEND=Agg python hydroguard.py
```

The notebook and script contain the same model code. The script exports outputs to `hydroguard_results/`. For real data, configure DATA_PATH, sensor/column names, units and metadata in the script or notebook.

## Executed results — synthetic software test only

All 18 cells completed in a local Jupyter kernel, not the hosted Colab service. 45 model/scenario/horizon combinations were evaluated (scikit-learn 1.8.0). The complete metric table is [here](results/synthetic_metrics.csv).

### Severe outage scenario (14-day blocks, target 30% additional masking)

Mean absolute error (m; lower is better):

| Model | 7 days | 14 days | 30 days |
| --- | ---: | ---: | ---: |
| Persistence | 0.1429 | 0.2315 | 0.4247 |
| Ridge | **0.1135** | **0.1372** | **0.1936** |
| Standard RF | 0.4358 | 0.5367 | 0.6966 |
| Missingness-feature RF | 0.4458 | 0.5578 | 0.7074 |
| HydroGuard (proposed RF) | 0.4867 | 0.5767 | 0.7515 |

Ridge achieved the lowest MAE in all nine scenario/horizon combinations. The proposed RF did **not** outperform persistence or Ridge and generated no positive alerts in this synthetic test; its F1 was 0. The synthetic series has a trend that tree models may struggle to extrapolate. This is a useful negative result, not evidence of real-world performance. At 14 days under severe outages, Ridge empirical interval coverage was 91.75%, while HydroGuard achieved 64.08% (nominal 90%; coverage is not guaranteed for dependent time series).

## Related research

| Study | Relationship |
| --- | --- |
| [Veness et al. (2022)](https://doi.org/10.1029/2022WR032165) | Local hydrological drought early warning using in-situ groundwater sensors; regional foundation |
| [Bridging gaps in sparse groundwater data (2025)](https://www.frontiersin.org/journals/water/articles/10.3389/frwa.2025.1726853/full) | Gap reconstruction rather than held-out future target evaluation |
| [Mind the gap (2026)](https://www.sciencedirect.com/science/article/pii/S2352801X26000974) | Missingness-aware groundwater forecasting, directly overlapping prior work |
| [Never Train a Deep Learning Model on a Single Well? (2026)](https://hess.copernicus.org/articles/30/2373/2026/index.html) | Local/global models and cross-well generalization |

Cell 16 includes qualitative comparisons; numerical scores across different datasets and evaluation designs are not directly comparable.

## Limitations and next steps

Acquire licensed real groundwater records, repeat experiments across independent wells and multiple outage seeds, consider change-from-last-observation targets or trend-extrapolating models, and validate alert thresholds with hydrologists. The training 90th-percentile depth threshold is an experimental screening proxy, not a hydrological drought definition. Missing data can be informative and simulated outages may not match field conditions. No drinking-water quality, pumping capacity, or community-level water supply is inferred from this model.

Independent prototype relevant to humanitarian water research; not an official Samawada product or peer-reviewed publication.


## Interactive research dashboard

[Open HydroGuard on GitHub Pages](https://nauman-irshad.github.io/HydroGuard-Explainable-Groundwater-Forecasting-Under-Sensor-Outages-in-Somalia/) (requires Pages configured for main / root). GitHub Pages serves the saved-results dashboard; fresh training requires Colab or a local Python runtime.

Open [index.html](index.html) from a local clone (saved-results mode), or start the Python backend for real model execution:

```bash
pip install -r requirements.txt
python server.py
```

Visit http://127.0.0.1:8000. The dashboard includes 45 saved experiments, 9,165 held-out forecasts, selectable model/horizon/outage, interval chart, paginated records, CSV exports, feature importance, literature comparison and the workflow image. The API executes trusted notebook cells to retrain the same five models on synthetic or user-provided daily groundwater data (date,depth_m). The server is local-only; no hosted backend has been deployed. Saved data is synthetic, not Somalia field measurements.

### Standalone HTML

Download [HydroGuard_Dashboard.html](HydroGuard_Dashboard.html) and open it directly in a browser. It embeds all saved forecast records, metrics, history, feature importance, literature comparison and workflow image. No internet is required for the dashboard itself. Fresh training requires running the local server and opening its index page.

Validation: all 45 saved-result filter combinations passed JavaScript DOM-stub tests (9,165 forecast records). The notebook training path was locally exercised twice, with generated data and with the generated CSV passed through the upload configuration; both returned 45 experiments. Full browser rendering and HTTP end-to-end testing are not claimed.

## Hosted deployment

Render free Python web service: build `pip install -r requirements.txt`; start `python server.py --host 0.0.0.0`; health `/api/health`. The server uses the platform PORT environment variable. Hosted CSV uploads travel to the remote backend; use only public, authorized, non-sensitive observations. Hosted row/date-span limit: 2,500. Free instance may sleep or be resource-limited; local execution remains available.
