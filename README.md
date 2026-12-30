# Leakage-Controlled Benchmarking of 25 Models for Hydropower Forecasting and Climate Projections in Türkiye

Code accompanying the manuscript

> Dursun B, Çetinkaya A, Aykut E, Ülker Dursun S. *Benchmarking statistical, machine learning, deep learning, fuzzy and foundation models for leakage-free hydropower potential forecasting and climate-driven projections: Evidence from Türkiye.* (manuscript submitted for publication).

Archived on Zenodo (all versions): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25678585.svg)](https://doi.org/10.5281/zenodo.25678585)

## Contents

| Path | Description |
|---|---|
| `notebooks/hydropower_forecasting_turkiye.ipynb` | Single Google Colab notebook in three parts: (1) EPİAŞ real-time generation (2016-01 – 2026-11) and ERA5-Land monthly data, national monthly dataset, capacity factor from official TEİAŞ capacity and validation against TEİAŞ monthly reports; (2) leakage-free walk-forward benchmark of 25 models (statistical, ML, DL, Chronos-Bolt, TSK-ANFIS, VMD hybrids, median ensemble) for h = 1, 3, 6, 12, Diebold–Mariano and Friedman–Nemenyi tests, monthly climatology as an additional reference, causal vs. leaky VMD experiment, SHAP and ablation; (3) bias-corrected CMIP6 projections to 2100 (6 GCMs, SSP2-4.5 and SSP5-8.5) with uncertainty partition. |
| `data/installed_capacity_hydro_teias.csv` | Year-end installed capacity of dam-type and run-of-river hydropower plants (TEİAŞ) and the annual effective capacity used in the capacity factor. 2026 = 2025 year-end value (assumption). |
| `analysis/capacity_sensitivity.py` | Sensitivity of the capacity-factor results to the capacity normalisation (previous year-end instead of the annual mean) for 15 statistical, machine-learning and VMD-LightGBM models, with significance tests. Needs `turkiye_hes_aylik.csv`, written by Part 1 of the notebook. |
| `results/` | Forecasts and metrics of the capacity sensitivity test (Table S5 of the supplementary material). |
| `figures_scripts/` | Scripts that redraw the English 300-dpi manuscript figures from the tabulated results: `python make_figs_en.py [output folder]`, `python make_figs_o3.py [output folder]`. |

## How to run

1. Open the notebook in Google Colab (Python 3.13) with a GPU runtime (needed for Part 2). Parts 1–2 were computed on an NVIDIA L4 (12 vCPUs, 56.9 GB RAM), except for the equal-sample leaky VMD hybrids, which were computed on an NVIDIA T4 (2 vCPUs, 13.6 GB RAM); Part 3 was computed on an NVIDIA T4 (8 vCPUs, 54.8 GB RAM); the archived notebook was executed end to end on an NVIDIA L4, loading cached results from Drive. Parts 1 and 3 also run on CPU.
2. Create the folder `MyDrive/SuAnalizi/` in Google Drive and copy `data/installed_capacity_hydro_teias.csv` there as `kurulu_guc_hes.csv`. For the optional validation step, place the TEİAŞ monthly *Elektrik Üretim-Tüketim Raporu* `.xlsx` files in `MyDrive/SuAnalizi/teias/`.
3. Credentials are never stored in the notebook; they are requested with `getpass` only when a download is needed:
   - EPİAŞ Transparency Platform account (https://seffaflik.epias.com.tr),
   - Copernicus Climate Data Store API token (https://cds.climate.copernicus.eu); accept the licences of `reanalysis-era5-land-monthly-means` and `projections-cmip6` once on the CDS website.
4. Run all cells (Runtime → Run all). All downloads and intermediate results are cached in Drive; re-running skips completed steps.

## Software versions used

Python 3.13.18; eptr2 1.4.3; numpy 2.4.6; pandas 2.2.3; scipy 1.16.3; scikit-learn 1.6.1; statsmodels 0.15.0; xgboost 3.4.1; lightgbm 4.6.0; catboost 1.2.10; torch 2.14.1; shap 0.54.1; vmdpy 0.2; chronos-forecasting 3.0.0; xarray 2025.12.0; netCDF4 1.7.6; regionmask 0.13.0; cdsapi 0.7.7; matplotlib 3.10.0; h5netcdf 1.9.0 (see `requirements.txt`).

## Data sources and terms

The notebook downloads data from the original providers; raw data are not redistributed here.
- EPİAŞ Transparency Platform – real-time generation by resource.
- TEİAŞ – Türkiye electricity generation–transmission statistics and monthly generation–consumption reports.
- ERA5-Land monthly averaged data (Copernicus Climate Change Service, https://doi.org/10.24381/cds.68d2bb30).
- CMIP6 climate projections (Copernicus Climate Data Store, `projections-cmip6`, https://doi.org/10.24381/cds.c866074c): MPI-ESM1-2-LR, MIROC6, MRI-ESM2-0, CNRM-CM6-1, UKESM1-0-LL, NorESM2-MM.

Contains modified Copernicus Climate Change Service information (2026).

## Version history

- **1.2.2** – capacity sensitivity test extended from three to 15 models, with its forecasts and metrics in `results/`; no benchmark result changed.
- **1.2.1** – figure scripts updated to the results of version 1.2.0 and to the figure numbers of the manuscript; `analysis/capacity_sensitivity.py` added; hardware record of the leaky VMD hybrids corrected (NVIDIA T4).
- **1.2.0** – BiLSTM read-out corrected (the backward state is now taken after the whole input window; the first run used the backward output at the last time step, which had seen one month only); BiLSTM and the median ensemble re-run, earlier forecasts kept in `out/oturum2/tahminler_bilstm_v1/` on Drive; Diebold–Mariano long-run variance falls back to Bartlett weights when the rectangular estimate is not positive; new section 2.12b with a monthly climatology reference, DM tests against it, Friedman–Nemenyi with the 24 target months as blocks, and MAE/MAPE/KGE tables.
- **1.1.0** – leakage experiment re-run with identical training samples for causal and leaky VMD hybrids; complete author metadata; the three session notebooks merged into one.
- **1.0.0** – first archived version.

## License

Code: MIT License (see `LICENSE`). Please cite the article and this repository (see `CITATION.cff`).
