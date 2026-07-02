# Retail Sales Forecasting Project

This repository contains the code and sample dataset used for a store-level daily sales forecasting study. The project converts hourly retail sales records into a store-day panel, builds time-based features, compares baseline and machine learning models, and produces a 30-day forward forecast with the selected LightGBM model.

## Project Scope

- Input data: masked store-level retail sales records.
- Target variable: daily net sales quantity per store.
- Modeling level: store x day.
- Main models: seasonal naive baselines, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, and LightGBM.
- Evaluation design: chronological train, validation, and test split.
- Main metric: WAPE, supported by MAE, RMSE, bias, and sMAPE.

## Repository Contents

| File | Purpose |
| --- | --- |
| `Fact_HourlySales_StudentSample_v2.csv` | Sample input dataset used by the scripts. |
| `analyze_sales_data.py` | Performs data quality checks and exploratory analysis. |
| `run_modeling_pipeline.py` | Builds the store-day panel, feature table, baseline models, and first model comparison. |
| `run_modeling_pipeline_v2_xgb_lgbm.py` | Adds XGBoost and LightGBM comparisons using the same feature and split design. |
| `run_30day_recursive_forecast_lightgbm.py` | Produces a 30-day recursive forecast with the selected LightGBM configuration. |
| `requirements.txt` | Python package requirements. |

## Setup

Use Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

On Windows, `py -3` can be used instead of `python`.

## Run Order

Run the scripts from the repository root in this order:

```bash
python analyze_sales_data.py
python run_modeling_pipeline.py
python run_modeling_pipeline_v2_xgb_lgbm.py
python run_30day_recursive_forecast_lightgbm.py
```

The scripts create output folders such as `figures/`, `outputs/`, `outputs_xgb_lgbm/`, and `outputs_30day_forecast/`. These generated folders are ignored by Git so the repository stays focused on source code and input data.

## Notes

- The time split is chronological; random train-test splitting is not used.
- The test period is reserved for final evaluation, not model selection.
- The model features exclude same-day target-derived sales totals to reduce leakage risk.
- Forecast quality is limited by the available time range and the absence of product, price, stock, and campaign-level data.
