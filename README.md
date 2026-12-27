# Leakage-free hydropower potential forecasting and CMIP6 projections for Türkiye

Code accompanying the manuscript

> Çetinkaya A, et al. *Benchmarking statistical, machine learning, deep learning, fuzzy and foundation models for leakage-free hydropower potential forecasting and climate-driven projections: Evidence from Türkiye.* (submitted to *Renewable Energy*).

Archived version: https://doi.org/10.5281/zenodo.XXXXXXX  <!-- replace after the first Zenodo release -->

## Contents

| Path | Description |
|---|---|
| `notebooks/01_data_validation_session1.ipynb` | Downloads EPİAŞ real-time generation (2016-01 – 2026-11) and ERA5-Land monthly fields, builds the national monthly dataset, computes the capacity factor with official TEİAŞ capacity, validates EPİAŞ against TEİAŞ monthly reports, lagged correlations. |
| `notebooks/02_benchmark_25_models_session2.ipynb` | Leakage-free expanding-window walk-forward benchmark of 25 models (statistical, ML, DL, Chronos-Bolt, TSK-ANFIS, VMD hybrids, median ensemble) for h = 1, 3, 6, 12; Diebold–Mariano and Friedman–Nemenyi tests; causal vs. leaky VMD experiment; SHAP; ablation; manuscript figures. |
| `notebooks/03_cmip6_projections_session3.ipynb` | ERA5-Land 1991–2026, CMIP6 (CDS `projections-cmip6`, 6 GCMs, historical + SSP2-4.5 + SSP5-8.5), quantile delta mapping, climate-only projection models, changes to 2100, uncertainty partition. |
| `data/installed_capacity_hydro_teias.csv` | Year-end installed capacity of dam-type and run-of-river hydropower plants (TEİAŞ) and the annual effective capacity used in the capacity factor. 2026 = 2025 year-end value (assumption). |
| `figures_scripts/` | Scripts that redraw the English 300-dpi manuscript figures from the tabulated results. |

## How to run

1. Open the notebooks in Google Colab (Python 3.13). Sessions 1 and 3 run on a CPU runtime; Session 2 uses a GPU (NVIDIA L4 was used).
2. Create the folder `MyDrive/SuAnalizi/` in Google Drive and copy `data/installed_capacity_hydro_teias.csv` there as `kurulu_guc_hes.csv`. For the optional validation step, place the TEİAŞ monthly *Elektrik Üretim-Tüketim Raporu* `.xlsx` files in `MyDrive/SuAnalizi/teias/`.
3. Credentials are never stored in the notebooks; they are requested with `getpass` only when a download is needed:
   - EPİAŞ Transparency Platform account (https://seffaflik.epias.com.tr),
   - Copernicus Climate Data Store API token (https://cds.climate.copernicus.eu); accept the licences of `reanalysis-era5-land-monthly-means` and `projections-cmip6` once on the CDS website.
4. Run the notebooks in order (01 → 02 → 03). All downloads and intermediate results are cached in Drive; re-running skips existing files.

## Software versions used

Python 3.13.18; numpy 2.4.6; pandas 2.2.3; scipy 1.16.3; scikit-learn 1.6.1; statsmodels 0.15.0; xgboost 3.4.1; lightgbm 4.6.0; catboost 1.2.10; torch 2.14.1; shap 0.54.1; vmdpy 0.2; chronos-forecasting 3.0.0; xarray 2025.12.0; netCDF4 1.7.6; regionmask 0.13.0; cdsapi 0.7.7; matplotlib 3.10.0 (see `requirements.txt`).

## Data sources and terms

The notebooks download data from the original providers; raw data are not redistributed here.
- EPİAŞ Transparency Platform – real-time generation by resource.
- TEİAŞ – Türkiye electricity generation–transmission statistics and monthly generation–consumption reports.
- ERA5-Land monthly averaged data (Copernicus Climate Change Service, https://doi.org/10.24381/cds.68d2bb30).
- CMIP6 climate projections (Copernicus Climate Data Store, `projections-cmip6`, https://doi.org/10.24381/cds.c866074c): MPI-ESM1-2-LR, MIROC6, MRI-ESM2-0, CNRM-CM6-1, UKESM1-0-LL, NorESM2-MM.

Contains modified Copernicus Climate Change Service information (2026).

## License

Code: MIT License (see `LICENSE`). Please cite the article and the Zenodo archive (see `CITATION.cff`).
