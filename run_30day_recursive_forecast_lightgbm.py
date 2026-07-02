"""Nihai LightGBM modeliyle 30 günlük recursive mağaza-gün ileri tahmini.

Bu script V1/V2 çıktılarını değiştirmez. V2'nin veri hazırlama, 95 feature,
preprocessing ve seçilmiş LightGBM ayarlarını yeniden kullanır; yalnız ileri
tahmin takvimine 2025 yılbaşı arifesi ve 2026 yılbaşı bilgilerini ekler.

Çalıştırma:
    py -3 run_30day_recursive_forecast_lightgbm.py
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_modeling_pipeline as base
import run_modeling_pipeline_v2_xgb_lgbm as v2


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_NAME = "outputs_30day_forecast"
FINAL_OUTPUT_DIR = BASE_DIR / OUTPUT_NAME
FORECAST_START = pd.Timestamp("2025-12-25")
FORECAST_END = pd.Timestamp("2026-01-23")
FORECAST_DATES = pd.date_range(FORECAST_START, FORECAST_END, freq="D")
NEW_YEAR_EVE = pd.Timestamp("2025-12-31")
NEW_YEAR_DAY = pd.Timestamp("2026-01-01")
LAST_V2_HOLIDAY = pd.Timestamp("2025-10-29")
MODEL_NAME = "LightGBM"
MODEL_PARAMS = {
    "learning_rate": 0.02,
    "min_child_samples": 30,
    "n_estimators": 700,
    "num_leaves": 63,
}

REPORTING_CLARITY_NOTE = (
    "31 Aralık yılbaşı arifesi resmî tatil olarak değil, özel gün/perakende dönemi "
    "göstergesi olarak kodlanmıştır. Bu nedenle `holiday_name` alanında resmî tatil "
    "görünmez; ilgili temsil `is_new_year_eve`, `is_special_day`, `special_day_name` "
    "ve `new_year_shopping_week` alanlarıyla sağlanır. 1 Ocak ise resmî tatil olarak "
    "`is_public_holiday=1`, `holiday_name=\"Yılbaşı\"` ve `holiday_group=\"new_year\"` "
    "alanlarıyla kodlanmıştır."
)

REQUIRED_FORECAST_COLUMNS = [
    "forecast_date",
    "store_id",
    "county",
    "location_type",
    "record_grain_type",
    "forecast_qty_raw",
    "forecast_qty_clipped_0",
    "forecast_horizon_day",
    "is_recursive_input_used",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_28",
    "dayofweek",
    "day_name",
    "is_weekend",
    "is_new_year_eve",
    "is_public_holiday",
    "holiday_name",
    "holiday_group",
    "is_special_day",
    "special_day_name",
    "special_day_group",
    "pre_special_day_7d",
    "post_special_day_7d",
    "new_year_shopping_week",
    "pre_new_year_7d",
    "lag_1_was_imputed",
    "lag_7_was_imputed",
    "rolling_mean_7_was_imputed",
    "rolling_mean_28_was_imputed",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_protected_sources() -> dict[str, str]:
    paths: list[Path] = []
    for name in [
        "Fact_HourlySales_StudentSample_v2.csv",
        "run_modeling_pipeline.py",
        "run_modeling_pipeline_v2_xgb_lgbm.py",
        "run_30day_recursive_forecast_lightgbm.py",
    ]:
        path = BASE_DIR / name
        if path.is_file():
            paths.append(path)
    for folder_name in ["outputs", "outputs_xgb_lgbm"]:
        folder = BASE_DIR / folder_name
        if folder.is_dir():
            paths.extend(path for path in folder.rglob("*") if path.is_file())
    return {str(path.resolve()): sha256_file(path) for path in sorted(set(paths))}


def save_csv(frame: pd.DataFrame, output_dir: Path, filename: str) -> None:
    path = output_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.8f")


def write_md(output_dir: Path, filename: str, content: str) -> None:
    path = output_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8", newline="\n")


def fmt_int(value: float | int) -> str:
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_num(value: float | int, decimals: int = 2) -> str:
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def yes_no(value: bool) -> str:
    return "Evet" if value else "Hayır"


def extend_forecast_calendar(panel_rows: pd.DataFrame) -> pd.DataFrame:
    """V2 takvimini korur; yalnız tahmin ufkundaki yılbaşı olaylarını düzeltir."""
    frame = base.add_calendar_and_event_features(panel_rows)
    d = frame["date"]

    shopping_week = d.between(pd.Timestamp("2025-12-25"), pd.Timestamp("2025-12-31"))
    pre_new_year = d.between(pd.Timestamp("2025-12-25"), pd.Timestamp("2025-12-30"))
    eve = d.eq(NEW_YEAR_EVE)
    new_year = d.eq(NEW_YEAR_DAY)

    frame["new_year_shopping_week"] = shopping_week.astype("int8")
    frame["pre_new_year_7d"] = pre_new_year.astype("int8")
    frame["is_new_year_eve"] = eve.astype("int8")

    frame.loc[eve, "is_special_day"] = np.int8(1)
    frame.loc[eve, "special_day_name"] = "Yılbaşı Arifesi"
    frame.loc[eve, "special_day_group"] = "new_year"

    frame.loc[new_year, "is_public_holiday"] = np.int8(1)
    frame.loc[new_year, "holiday_name"] = "Yılbaşı"
    frame.loc[new_year, "holiday_group"] = "new_year"
    frame.loc[new_year, "holiday_length"] = np.int8(1)
    frame.loc[new_year, ["is_arife", "is_religious_holiday", "is_national_holiday"]] = np.int8(0)

    iso = d.dt.isocalendar()
    holiday_iso = NEW_YEAR_DAY.isocalendar()
    new_year_week = (iso.year.astype(int) == holiday_iso.year) & (iso.week.astype(int) == holiday_iso.week)
    frame.loc[new_year_week, "is_holiday_week"] = np.int8(1)

    through_new_year = d.le(NEW_YEAR_DAY)
    frame.loc[through_new_year, "days_to_next_public_holiday"] = (
        NEW_YEAR_DAY - d[through_new_year]
    ).dt.days.astype(float)
    before_new_year = d.lt(NEW_YEAR_DAY)
    frame.loc[before_new_year, "days_since_last_public_holiday"] = (
        d[before_new_year] - LAST_V2_HOLIDAY
    ).dt.days.astype(float)
    on_or_after_new_year = d.ge(NEW_YEAR_DAY)
    frame.loc[on_or_after_new_year, "days_since_last_public_holiday"] = (
        d[on_or_after_new_year] - NEW_YEAR_DAY
    ).dt.days.astype(float)

    for window in [1, 3, 7, 14]:
        frame[f"pre_public_holiday_{window}d"] = d.between(
            NEW_YEAR_DAY - pd.Timedelta(days=window), NEW_YEAR_DAY - pd.Timedelta(days=1)
        ).astype("int8")
    for window in [1, 3, 7]:
        frame[f"post_public_holiday_{window}d"] = d.between(
            NEW_YEAR_DAY + pd.Timedelta(days=1), NEW_YEAR_DAY + pd.Timedelta(days=window)
        ).astype("int8")

    for window in [1, 3, 7, 14]:
        frame[f"pre_special_day_{window}d"] = d.between(
            NEW_YEAR_EVE - pd.Timedelta(days=window), NEW_YEAR_EVE - pd.Timedelta(days=1)
        ).astype("int8")
    for window in [1, 3, 7]:
        frame[f"post_special_day_{window}d"] = d.between(
            NEW_YEAR_EVE + pd.Timedelta(days=1), NEW_YEAR_EVE + pd.Timedelta(days=window)
        ).astype("int8")

    return frame


def history_feature_values(series: pd.Series, forecast_date: pd.Timestamp) -> dict[str, float]:
    """V2 add_history_features ile aynı takvim bazlı geçmiş hesaplarını üretir."""
    series = series.copy()
    series.index = pd.DatetimeIndex(series.index)
    start = series.index.min()
    prior_end = forecast_date - pd.Timedelta(days=1)
    prior = series.reindex(pd.date_range(start, prior_end, freq="D")).astype(float)

    result: dict[str, float] = {}
    for lag in [1, 2, 3, 7, 14, 21, 28]:
        result[f"lag_{lag}"] = float(prior.get(forecast_date - pd.Timedelta(days=lag), np.nan))
    for window in [7, 14, 28]:
        result[f"rolling_mean_{window}"] = float(prior.tail(window).mean())
    for window in [7, 14]:
        result[f"rolling_median_{window}"] = float(prior.tail(window).median())
        result[f"rolling_std_{window}"] = float(prior.tail(window).std())
    result["rolling_min_7"] = float(prior.tail(7).min())
    result["rolling_max_7"] = float(prior.tail(7).max())
    result["store_expanding_mean_shifted"] = float(prior.mean())
    result["store_expanding_median_shifted"] = float(prior.median())
    result["store_observation_count_until_yesterday"] = float(prior.notna().sum())
    return result


def history_map(panel: pd.DataFrame, stores: Iterable[object]) -> dict[object, pd.Series]:
    selected = panel[panel["store_id"].isin(list(stores))]
    result: dict[object, pd.Series] = {}
    for store_id, group in selected.groupby("store_id", sort=False):
        result[store_id] = group.sort_values("date").set_index("date")["net_sales_qty"].astype(float)
    return result


def verify_history_equivalence(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    active_stores: list[object],
) -> tuple[bool, float]:
    histories = history_map(panel, active_stores)
    expected = features[
        features["date"].eq(panel["date"].max()) & features["store_id"].isin(active_stores)
    ].set_index("store_id")
    max_difference = 0.0
    for store_id in active_stores:
        manual = history_feature_values(histories[store_id], panel["date"].max())
        for feature in base.LAG_FEATURES + base.ROLLING_FEATURES + base.EXPANDING_FEATURES:
            left = manual[feature]
            right = float(expected.loc[store_id, feature])
            if math.isnan(left) and math.isnan(right):
                continue
            if not np.isclose(left, right, rtol=1e-10, atol=1e-8):
                return False, float("inf")
            max_difference = max(max_difference, abs(left - right))
    return True, max_difference


def build_current_rows(
    static_stores: pd.DataFrame,
    histories: dict[object, pd.Series],
    forecast_date: pd.Timestamp,
) -> pd.DataFrame:
    rows = static_stores.copy()
    rows["date"] = forecast_date
    rows = extend_forecast_calendar(rows)
    history_rows = []
    for store_id in rows["store_id"]:
        history_rows.append({"store_id": store_id, **history_feature_values(histories[store_id], forecast_date)})
    history_frame = pd.DataFrame(history_rows)
    rows = rows.merge(history_frame, on="store_id", how="left", validate="one_to_one")
    missing_columns = [col for col in v2.ALL_FEATURE_COLUMNS if col not in rows.columns]
    if missing_columns:
        raise RuntimeError(f"Forecast feature kolonları eksik: {missing_columns}")
    return rows.sort_values("store_id").reset_index(drop=True)


def recursive_forecast(
    pipeline,
    panel: pd.DataFrame,
    static_stores: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    active_stores = static_stores["store_id"].tolist()
    histories = history_map(panel, active_stores)
    outputs: list[pd.DataFrame] = []
    raw_missing_cells = 0
    transformed_nonfinite_cells = 0
    numeric_features = [
        col for col in v2.ALL_FEATURE_COLUMNS if col not in base.KNOWN_CATEGORICAL
    ]
    numeric_imputer = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )
    numeric_fill = dict(zip(numeric_features, numeric_imputer.statistics_))

    for horizon, forecast_date in enumerate(FORECAST_DATES, start=1):
        current = build_current_rows(static_stores, histories, forecast_date)
        model_frame = current[v2.ALL_FEATURE_COLUMNS]
        raw_missing_cells += int(model_frame.isna().sum().sum())

        transformed = pipeline.named_steps["preprocessor"].transform(model_frame)
        transformed_array = np.asarray(transformed, dtype=float)
        transformed_nonfinite_cells += int((~np.isfinite(transformed_array)).sum())
        prediction = np.asarray(pipeline.named_steps["model"].predict(transformed_array), dtype=float)
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"Sonlu olmayan tahmin üretildi: {forecast_date.date()}")

        if horizon > 1:
            previous = outputs[-1].set_index("store_id")["forecast_qty_raw"]
            lag_check = current.set_index("store_id")["lag_1"]
            if not np.allclose(lag_check.loc[previous.index], previous, rtol=1e-10, atol=1e-8):
                raise RuntimeError(f"Recursive lag_1 kontrolü başarısız: {forecast_date.date()}")

        output = current[
            [
                "store_id", "county", "location_type", "record_grain_type",
                "lag_1", "lag_7", "rolling_mean_7", "rolling_mean_28",
                "dayofweek", "day_name", "is_weekend", "is_new_year_eve",
                "is_public_holiday", "holiday_name", "holiday_group", "is_special_day",
                "special_day_name", "special_day_group", "pre_special_day_7d",
                "post_special_day_7d", "new_year_shopping_week", "pre_new_year_7d",
            ]
        ].copy()
        output.insert(0, "forecast_date", forecast_date)
        output["forecast_qty_raw"] = prediction
        output["forecast_qty_clipped_0"] = np.clip(prediction, 0, None)
        output["forecast_horizon_day"] = horizon
        output["is_recursive_input_used"] = np.int8(horizon > 1)
        for feature in ["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_28"]:
            output[f"{feature}_was_imputed"] = output[feature].isna().astype("int8")
            output[feature] = output[feature].fillna(float(numeric_fill[feature]))
        output = output[REQUIRED_FORECAST_COLUMNS]
        outputs.append(output)

        for store_id, value in zip(current["store_id"], prediction):
            histories[store_id].loc[forecast_date] = float(value)

        print(f"[FORECAST] t+{horizon:02d} {forecast_date:%Y-%m-%d}: {prediction.sum():,.2f}")

    forecast = pd.concat(outputs, ignore_index=True)
    return forecast, {
        "raw_model_feature_missing_cells_before_imputation": raw_missing_cells,
        "transformed_nonfinite_cells_after_imputation": transformed_nonfinite_cells,
    }


def make_summary_tables(forecast: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daily = (
        forecast.groupby("forecast_date", as_index=False)
        .agg(
            total_forecast_qty_raw=("forecast_qty_raw", "sum"),
            total_forecast_qty_clipped_0=("forecast_qty_clipped_0", "sum"),
            store_count=("store_id", "nunique"),
            day_name=("day_name", "first"),
            is_weekend=("is_weekend", "first"),
            is_new_year_eve=("is_new_year_eve", "first"),
            is_public_holiday=("is_public_holiday", "first"),
            holiday_name=("holiday_name", "first"),
            holiday_group=("holiday_group", "first"),
            is_special_day=("is_special_day", "first"),
            special_day_name=("special_day_name", "first"),
            special_day_group=("special_day_group", "first"),
            pre_special_day_7d=("pre_special_day_7d", "first"),
            post_special_day_7d=("post_special_day_7d", "first"),
            new_year_shopping_week=("new_year_shopping_week", "first"),
            pre_new_year_7d=("pre_new_year_7d", "first"),
        )
        .sort_values("forecast_date")
        .reset_index(drop=True)
    )

    location = (
        forecast.groupby(["forecast_date", "location_type"], as_index=False, dropna=False)
        .agg(
            total_forecast_qty_raw=("forecast_qty_raw", "sum"),
            total_forecast_qty_clipped_0=("forecast_qty_clipped_0", "sum"),
            store_count=("store_id", "nunique"),
        )
        .sort_values(["forecast_date", "location_type"])
        .reset_index(drop=True)
    )

    store_total = (
        forecast.groupby(["store_id", "county", "location_type", "record_grain_type"], as_index=False, dropna=False)
        .agg(
            total_forecast_qty_raw=("forecast_qty_raw", "sum"),
            total_forecast_qty_clipped_0=("forecast_qty_clipped_0", "sum"),
            average_daily_forecast_qty_raw=("forecast_qty_raw", "mean"),
            min_daily_forecast_qty_raw=("forecast_qty_raw", "min"),
            max_daily_forecast_qty_raw=("forecast_qty_raw", "max"),
            negative_raw_forecast_count=("forecast_qty_raw", lambda x: int((x < 0).sum())),
        )
        .sort_values("total_forecast_qty_raw", ascending=False)
        .reset_index(drop=True)
    )
    store_total.insert(0, "forecast_rank", np.arange(1, len(store_total) + 1))
    top10 = store_total.head(10).copy()
    new_year_period = daily[daily["forecast_date"].between("2025-12-25", "2026-01-03")].copy()
    return {
        "daily": daily,
        "location": location,
        "store_total": store_total,
        "top10": top10,
        "new_year_period": new_year_period,
    }


def plot_outputs(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    daily = tables["daily"]
    location = tables["location"]
    top10 = tables["top10"].sort_values("total_forecast_qty_raw")

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(daily["forecast_date"], daily["total_forecast_qty_raw"], marker="o", linewidth=2, label="Ham tahmin")
    ax.plot(daily["forecast_date"], daily["total_forecast_qty_clipped_0"], linestyle="--", linewidth=1.5, label="0'a kırpılmış")
    ax.set_title("30 Günlük Günlük Toplam Satış Tahmini")
    ax.set_ylabel("Net satış adedi")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_dir / "01_daily_total_30day_forecast.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(daily["forecast_date"], daily["total_forecast_qty_raw"], marker="o", color="#1F77B4", linewidth=2)
    ax.axvspan(pd.Timestamp("2025-12-25"), NEW_YEAR_EVE, color="#F4C95D", alpha=0.18, label="Yılbaşı alışveriş haftası")
    ax.axvline(NEW_YEAR_EVE, color="#D62728", linestyle="--", linewidth=1.6, label="31 Aralık")
    ax.axvline(NEW_YEAR_DAY, color="#2CA02C", linestyle="--", linewidth=1.6, label="1 Ocak")
    ax.set_title("30 Günlük Tahmin — Yılbaşı Dönemi Vurgusu")
    ax.set_ylabel("Net satış adedi")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend(ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_dir / "02_daily_total_30day_forecast_new_year_highlight.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    for location_type, group in location.groupby("location_type", dropna=False):
        ax.plot(group["forecast_date"], group["total_forecast_qty_raw"], linewidth=1.8, label=str(location_type))
    ax.set_title("Lokasyon Tipine Göre Günlük Tahmin")
    ax.set_ylabel("Net satış adedi")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend(title="Lokasyon tipi", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_dir / "03_location_type_forecast.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top10["store_id"].astype(str), top10["total_forecast_qty_raw"], color="#4E79A7")
    ax.set_title("Toplam 30 Günlük Tahmini En Yüksek 10 Mağaza")
    ax.set_xlabel("30 günlük ham tahmin")
    fig.tight_layout()
    fig.savefig(figure_dir / "04_top10_stores_forecast.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    zoom = daily[daily["forecast_date"].between("2025-12-25", "2026-01-03")]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.plot(zoom["forecast_date"], zoom["total_forecast_qty_raw"], marker="o", linewidth=2.2, color="#7B2CBF")
    ax.axvline(NEW_YEAR_EVE, color="#D62728", linestyle="--", label="31 Aralık")
    ax.axvline(NEW_YEAR_DAY, color="#2CA02C", linestyle="--", label="1 Ocak")
    for _, row in zoom.iterrows():
        ax.annotate(fmt_int(row["total_forecast_qty_raw"]), (row["forecast_date"], row["total_forecast_qty_raw"]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_title("Yılbaşı Dönemi Tahmini: 25 Aralık 2025 – 3 Ocak 2026")
    ax.set_ylabel("Net satış adedi")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_dir / "05_new_year_period_zoom.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def computed_findings(forecast: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    daily = tables["daily"].set_index("forecast_date")
    average_30 = float(daily["total_forecast_qty_raw"].mean())
    eve = float(daily.loc[NEW_YEAR_EVE, "total_forecast_qty_raw"])
    new_year = float(daily.loc[NEW_YEAR_DAY, "total_forecast_qty_raw"])
    shopping = daily.loc[pd.Timestamp("2025-12-25"):NEW_YEAR_EVE, "total_forecast_qty_raw"]
    next_week = daily.loc[NEW_YEAR_DAY:pd.Timestamp("2026-01-07"), "total_forecast_qty_raw"]
    normal_mask = (
        daily["new_year_shopping_week"].eq(0)
        & daily["is_new_year_eve"].eq(0)
        & daily["is_public_holiday"].eq(0)
    )
    normal_average = float(daily.loc[normal_mask, "total_forecast_qty_raw"].mean())
    peak_date = daily["total_forecast_qty_raw"].idxmax()
    peak_value = float(daily.loc[peak_date, "total_forecast_qty_raw"])

    store_avg = forecast.groupby("store_id")["forecast_qty_raw"].mean()
    eve_store = forecast[forecast["forecast_date"].eq(NEW_YEAR_EVE)].set_index("store_id")["forecast_qty_raw"]
    ny_store = forecast[forecast["forecast_date"].eq(NEW_YEAR_DAY)].set_index("store_id")["forecast_qty_raw"]
    return {
        "average_30": average_30,
        "eve": eve,
        "new_year": new_year,
        "eve_above_average": eve > average_30,
        "new_year_above_average": new_year > average_30,
        "shopping_week_average": float(shopping.mean()),
        "next_week_average": float(next_week.mean()),
        "shopping_above_next": float(shopping.mean()) > float(next_week.mean()),
        "normal_average": normal_average,
        "peak_date": peak_date,
        "peak_value": peak_value,
        "eve_store_above_count": int((eve_store > store_avg).sum()),
        "new_year_store_above_count": int((ny_store > store_avg).sum()),
        "store_count": int(forecast["store_id"].nunique()),
        "negative_count": int((forecast["forecast_qty_raw"] < 0).sum()),
        "raw_total": float(forecast["forecast_qty_raw"].sum()),
        "clipped_total": float(forecast["forecast_qty_clipped_0"].sum()),
    }


def build_new_year_analysis(findings: dict[str, object]) -> str:
    return f"""
# Yılbaşı Dönemi İleri Tahmin Analizi

## Kapsam

Bu analiz, nihai LightGBM modelinin 2025-12-25–2026-01-23 dönemine ait **recursive ileri tahminlerini** değerlendirir. Gelecek gerçekleşmeleri bilinmediğinden performans metriği veya nedensel etki ölçümü değildir.

### Resmî Tatil ve Özel Gün Ayrımı

{REPORTING_CLARITY_NOTE}

## Bulgular

1. **31 Aralık 2025 — Yılbaşı Arifesi:** Günlük toplam ham tahmin **{fmt_num(findings['eve'])}** adettir. Bu değer 30 günlük ortalama olan **{fmt_num(findings['average_30'])}** adedin **{'üzerindedir' if findings['eve_above_average'] else 'altındadır'}**.
2. **1 Ocak 2026 — Yılbaşı:** Günlük toplam ham tahmin **{fmt_num(findings['new_year'])}** adettir ve 30 günlük ortalamanın **{'üzerindedir' if findings['new_year_above_average'] else 'altındadır'}**.
3. **Hafta karşılaştırması:** 25–31 Aralık yılbaşı alışveriş haftası günlük ortalaması **{fmt_num(findings['shopping_week_average'])}**, 1–7 Ocak ortalaması **{fmt_num(findings['next_week_average'])}** adettir. İlk dönem ikinci döneme göre **{'daha yüksek' if findings['shopping_above_next'] else 'daha düşük veya eşit'}** tahmin edilmiştir.
4. **Mağaza ve toplam seviye:** 31 Aralık tahmini {findings['eve_store_above_count']}/{findings['store_count']} mağazada kendi 30 günlük mağaza ortalamasının üzerindedir; 1 Ocak için bu sayı {findings['new_year_store_above_count']}/{findings['store_count']} mağazadır. Toplam serinin en yüksek günü **{pd.Timestamp(findings['peak_date']):%Y-%m-%d}** ve tahmini **{fmt_num(findings['peak_value'])}** adettir. Dolayısıyla pik davranışı yalnız toplamda değil, mağaza bazındaki yaygınlığıyla birlikte değerlendirilmelidir.
5. **Temsil eden feature'lar:** Etki; `is_new_year_eve`, `is_special_day`, `special_day_name`, `new_year_shopping_week`, `pre_new_year_7d`, 1 Ocak için `is_public_holiday`, `holiday_name`, `holiday_group`, `is_holiday_week`, tatil mesafeleri ve temel takvim alanları üzerinden temsil edilir. Recursive lag/rolling alanları önceki tahminlerin etkisini sonraki günlere taşır.
6. **1 Ocak ihtiyatı:** Gerçek mağaza açılış/kapanış ve çalışma saati planı bilinmemektedir. Model tüm aktif mağazalar için satır üretir; kapalı mağazalar varsa 1 Ocak toplamı operasyonel olarak yukarı yanlı olabilir.

## Doğru Yorum Çerçevesi

Model tahminleri yılbaşı arifesi ve yılbaşı alışveriş haftasında göreli artış/azalış göstermektedir. Ancak gerçek kampanya, stok ve mağaza çalışma saati verileri olmadığı için bu sonuçlar operasyonel tahmin olarak yorumlanmalı; nedensel yılbaşı etkisi olarak sunulmamalıdır.
"""


def build_forecast_report(
    findings: dict[str, object],
    tables: dict[str, pd.DataFrame],
    training_rows: int,
    active_store_count: int,
) -> str:
    location_total = (
        tables["location"].groupby("location_type", dropna=False)["total_forecast_qty_raw"].sum().sort_values(ascending=False)
    )
    location_lines = "\n".join(f"- **{idx}:** {fmt_num(value)} adet" for idx, value in location_total.items())
    top_lines = "\n".join(
        f"- **{row.store_id}:** {fmt_num(row.total_forecast_qty_raw)} adet ({row.location_type})"
        for row in tables["top10"].itertuples()
    )
    return f"""
# Nihai LightGBM Modeli ile 30 Günlük İleri Tahmin Raporu

## 1. Amaç

V2'de doğrulama WAPE'sine göre seçilen nihai modelin operasyonel kullanımını göstermek amacıyla mağaza-gün düzeyinde 30 günlük ileri tahmin üretilmiştir. Bu aşama yeni bir model karşılaştırması değildir.

## 2. Kullanılan Nihai Model

- Model: **LightGBM**
- V2 validation WAPE: **%17,35**
- V2 test WAPE: **%23,00**
- Parametreler: `learning_rate=0.02`, `min_child_samples=30`, `n_estimators=700`, `num_leaves=63`
- Yeniden fit: train + validation + test dahil **{fmt_int(training_rows)}** gözlenen mağaza-gün satırının tamamı

V2 validation/test metrikleri geçmiş dönem değerlendirmesidir; aşağıdaki gelecek tahminleri için performans metriği değildir.

## 3. Tahmin Dönemi

**2025-12-25 – 2026-01-23**, 30 gün ve son gözlem tarihinde aktif **{active_store_count}** mağaza.

## 4. Tahmin Ufku ve Recursive Yaklaşım

Bu çalışma V2'deki t+1 test değerlendirmesinden farklı, **30 günlük recursive çok-adımlı ileri tahmin** uygulamasıdır. İlk gün gerçek geçmişten; ikinci günden itibaren lag/rolling alanlarının bir bölümü önceki **ham tahminlerden** beslenir. Ufuk uzadıkça hata birikimi ve dağılım kayması riski artar.

## 5. Kullanılan Feature'lar

V2 ile aynı 95 model feature'ı, aynı median/most-frequent imputation ve `OneHotEncoder(handle_unknown="ignore")` zinciri kullanılmıştır. Aynı gün hedef, ciro, fiyat, brüt satış, iade ve `observed_hour_count` modele verilmemiştir. Geçmiş satış sinyalleri takvim bazlı lag, rolling ve expanding alanlarıdır.

## 6. Yılbaşı Feature Güncellemesi

- 25–31 Aralık: `new_year_shopping_week=1`
- 25–30 Aralık: `pre_new_year_7d=1`
- 31 Aralık: `is_new_year_eve=1`, `is_special_day=1`, `special_day_name="Yılbaşı Arifesi"`
- 1 Ocak 2026: `is_public_holiday=1`, `holiday_name="Yılbaşı"`, `holiday_group="new_year"`, `is_holiday_week=1`
- 1 Ocak ve sonrasında tatil mesafeleri 2026 yılbaşı kaydıyla güncellenmiştir.

### Resmî Tatil ve Özel Gün Ayrımı

{REPORTING_CLARITY_NOTE}

## 7. Günlük Toplam Tahmin Bulguları

- 30 günlük ham toplam: **{fmt_num(findings['raw_total'])}**
- 0'a kırpılmış operasyonel toplam: **{fmt_num(findings['clipped_total'])}**
- Günlük ham ortalama: **{fmt_num(findings['average_30'])}**
- En yüksek tahminli gün: **{pd.Timestamp(findings['peak_date']):%Y-%m-%d}**, **{fmt_num(findings['peak_value'])}**
- Negatif ham mağaza-gün tahmini: **{fmt_int(findings['negative_count'])}**

Ana çıktı negatif tahminleri korur; çünkü hedef net satış/iade nedeniyle negatif olabilir. `forecast_qty_clipped_0` yalnız negatif planlama miktarının anlamlı olmadığı operasyonel kullanım için ayrı bir alternatiftir. Recursive geçmişe ham tahmin eklenmiştir.

## 8. Lokasyon Tipi Kırılımı

{location_lines}

## 9. Mağaza Bazlı Tahmin Bulguları

Toplam tahmini en yüksek ilk mağazalar:

{top_lines}

## 10. Yılbaşı Dönemi Analizi

- 31 Aralık tahmini: **{fmt_num(findings['eve'])}**; 30 günlük ortalamanın **{'üzerinde' if findings['eve_above_average'] else 'altında'}**.
- 1 Ocak tahmini: **{fmt_num(findings['new_year'])}**; 30 günlük ortalamanın **{'üzerinde' if findings['new_year_above_average'] else 'altında'}**.
- 25–31 Aralık ortalaması: **{fmt_num(findings['shopping_week_average'])}**.
- 1–7 Ocak ortalaması: **{fmt_num(findings['next_week_average'])}**.

Ayrıntılı ve ihtiyatlı yorum `new_year_forecast_analysis.md` dosyasındadır.

## 11. Dikkat Edilmesi Gerekenler

- Gelecek gerçek değerleri yoktur; WAPE, MAE veya RMSE hesaplanmamıştır.
- Recursive yapıda önceki tahmin hataları sonraki lag/rolling alanlarına taşınabilir.
- Gerçek kampanya, indirim, fiyat, stok ve mağaza çalışma saati verileri yoktur.
- 1 Ocak'ta hangi mağazaların açık olduğu bilinmemektedir.
- Train döneminde 2026 gözlemi yoktur; yıl ve bazı olay kombinasyonları dağılım dışıdır.
- Tahminler operasyonel öngörüdür; nedensel yılbaşı etkisi değildir.

## 12. Final Rapora Eklenebilecek Kısa Metin

Doğrudan kullanılabilir akademik bölüm `report_insert_30day_forecast_section.md` dosyasında sunulmuştur.
"""


def build_report_insert(findings: dict[str, object], active_store_count: int) -> str:
    return f"""
# Nihai LightGBM Modeli ile 30 Günlük İleri Tahmin Uygulaması

Model karşılaştırması sonucunda validation WAPE ölçütüne göre LightGBM nihai model olarak seçilmiştir. Model, geçmiş test döneminde %23,00 WAPE üretmiştir. Ardından modelin operasyonel kullanım biçimini göstermek amacıyla tüm gözlenen mağaza-gün verisi üzerinde yeniden fit edilmiş ve 2025-12-25–2026-01-23 dönemi için 30 günlük ileri tahmin uygulaması gerçekleştirilmiştir. Tahminler son gözlem tarihinde aktif olan {active_store_count} mağaza için mağaza-gün düzeyinde üretilmiş; günlük toplam, lokasyon tipi ve mağaza bazında ayrıca özetlenmiştir. Otuz günlük ham tahmin toplamı {fmt_num(findings['raw_total'])} net satış adedidir.

İleri tahmin dönemi için gerçekleşen satış değerleri henüz bilinmediğinden WAPE, MAE veya RMSE gibi hata metrikleri hesaplanmamıştır. Bu nedenle sonuçlar gelecek dönem performans ölçümü değil, modelin ileri tahmin uygulaması olarak değerlendirilmiştir. Çok adımlı tahmin recursive yapıda yürütülmüş; ilk gün geçmiş gerçekleşmelerden, sonraki günler ise gerektiğinde önceki ham tahminlerden türetilen lag ve rolling değişkenlerinden beslenmiştir. Bu yapı, tahmin ufku uzadıkça hata birikimi riski taşımaktadır.

{REPORTING_CLARITY_NOTE}

Takvim bileşeninde 31 Aralık 2025 yılbaşı arifesi ve 1 Ocak 2026 resmi tatili ayrıca işaretlenmiş; yılbaşı alışveriş haftası ile tatil mesafesi değişkenleri güncellenmiştir. Yılbaşı dönemindeki tahminler operasyonel öngörü olarak yorumlanmalıdır. Gerçek kampanya, stok, fiyat ve mağaza çalışma saati bilgileri bulunmadığından tahminlerden nedensel bir yılbaşı etkisi sonucu çıkarılmamıştır. Net satış hedefi iadeler nedeniyle negatif değer içerebildiği için ana tahminler kırpılmadan saklanmış; negatif planlama miktarının uygun olmadığı kullanım senaryoları için 0 alt sınırına sahip ayrı bir operasyonel alan sağlanmıştır.
"""


def build_qa_report(
    forecast: pd.DataFrame,
    pipeline,
    output_dir: Path,
    feature_diagnostics: dict[str, int],
    history_equivalent: bool,
    max_history_difference: float,
) -> str:
    date_count = int(forecast["forecast_date"].nunique())
    store_count = int(forecast["store_id"].nunique())
    counts = forecast.groupby("store_id").size()
    every_store_30 = bool((counts == 30).all())
    prediction_nan = int(forecast[["forecast_qty_raw", "forecast_qty_clipped_0"]].isna().sum().sum())
    required_feature_nan = int(
        forecast[["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_28"]].isna().sum().sum()
    )
    eve_ok = bool(
        forecast.loc[forecast["forecast_date"].eq(NEW_YEAR_EVE), ["is_new_year_eve", "is_special_day"]]
        .eq(1).all().all()
    )
    ny_ok = bool(
        forecast.loc[forecast["forecast_date"].eq(NEW_YEAR_DAY), "is_public_holiday"].eq(1).all()
        and forecast.loc[forecast["forecast_date"].eq(NEW_YEAR_DAY), "holiday_name"].eq("Yılbaşı").all()
    )
    recursive_ok = bool(
        forecast.loc[forecast["forecast_horizon_day"].eq(1), "is_recursive_input_used"].eq(0).all()
        and forecast.loc[forecast["forecast_horizon_day"].gt(1), "is_recursive_input_used"].eq(1).all()
    )
    negative_count = int((forecast["forecast_qty_raw"] < 0).sum())
    clipped_ok = bool(
        forecast["forecast_qty_clipped_0"].ge(0).all()
        and np.allclose(forecast["forecast_qty_clipped_0"], forecast["forecast_qty_raw"].clip(lower=0))
    )
    expected_csv = [
        "store_day_30day_forecast.csv", "daily_total_30day_forecast.csv",
        "location_type_30day_forecast.csv", "store_total_30day_forecast.csv",
        "top10_stores_30day_forecast.csv", "new_year_period_forecast.csv",
    ]
    expected_figures = [
        "01_daily_total_30day_forecast.png", "02_daily_total_30day_forecast_new_year_highlight.png",
        "03_location_type_forecast.png", "04_top10_stores_forecast.png", "05_new_year_period_zoom.png",
    ]
    csv_ok = all((output_dir / name).is_file() for name in expected_csv)
    figures_ok = all((output_dir / "figures" / name).is_file() for name in expected_figures)
    daily_summary = pd.read_csv(
        output_dir / "daily_total_30day_forecast.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_date"],
    )
    new_year_summary = pd.read_csv(
        output_dir / "new_year_period_forecast.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_date"],
    )
    daily_special_columns = {
        "is_special_day", "special_day_name", "special_day_group",
        "pre_special_day_7d", "post_special_day_7d",
    }
    new_year_event_columns = {
        "is_special_day", "special_day_name", "special_day_group", "is_new_year_eve",
        "is_public_holiday", "holiday_name", "holiday_group", "new_year_shopping_week",
        "pre_new_year_7d",
    }
    daily_columns_ok = daily_special_columns.issubset(daily_summary.columns)
    new_year_columns_ok = new_year_event_columns.issubset(new_year_summary.columns)
    daily_eve = daily_summary[daily_summary["forecast_date"].eq(NEW_YEAR_EVE)]
    daily_new_year = daily_summary[daily_summary["forecast_date"].eq(NEW_YEAR_DAY)]
    daily_eve_ok = bool(
        len(daily_eve) == 1
        and daily_eve["is_special_day"].eq(1).all()
        and daily_eve["special_day_name"].eq("Yılbaşı Arifesi").all()
        and daily_eve["special_day_group"].eq("new_year").all()
        and daily_eve["holiday_name"].eq("none").all()
    )
    daily_new_year_ok = bool(
        len(daily_new_year) == 1
        and daily_new_year["is_public_holiday"].eq(1).all()
        and daily_new_year["holiday_name"].eq("Yılbaşı").all()
        and daily_new_year["holiday_group"].eq("new_year").all()
    )
    report_texts = [
        (output_dir / name).read_text(encoding="utf-8")
        for name in [
            "30day_forecast_report.md", "new_year_forecast_analysis.md",
            "report_insert_30day_forecast_section.md",
        ]
    ]
    reporting_explanation_ok = all(REPORTING_CLARITY_NOTE in text for text in report_texts)
    model_feature_count = len(v2.ALL_FEATURE_COLUMNS)
    transformed_ok = feature_diagnostics["transformed_nonfinite_cells_after_imputation"] == 0
    rows = [
        ("Tahmin dönemi tam 30 gün mü?", date_count == 30 and forecast["forecast_date"].min() == FORECAST_START and forecast["forecast_date"].max() == FORECAST_END, f"{date_count} benzersiz gün; {forecast['forecast_date'].min():%Y-%m-%d}–{forecast['forecast_date'].max():%Y-%m-%d}"),
        ("Her aktif mağaza için 30 tahmin satırı var mı?", every_store_30, f"{store_count} mağaza; toplam {len(forecast)} satır"),
        ("Tahminlerde NaN var mı?", prediction_nan == 0, f"Tahmin alanlarında {prediction_nan} NaN"),
        ("Forecast feature'larında NaN var mı?", required_feature_nan == 0 and transformed_ok, f"Çıktıdaki temel geçmiş feature'larında {required_feature_nan} NaN; 95 model feature'ında preprocessing öncesi {feature_diagnostics['raw_model_feature_missing_cells_before_imputation']} eksik hücre median imputer ile işlendi; dönüşüm sonrası {feature_diagnostics['transformed_nonfinite_cells_after_imputation']} sonlu olmayan hücre"),
        ("2025-12-31 özel gün olarak işaretlendi mi?", eve_ok, "`is_new_year_eve=1`, `is_special_day=1`"),
        ("2026-01-01 public holiday olarak işaretlendi mi?", ny_ok, "`is_public_holiday=1`, `holiday_name=Yılbaşı`"),
        ("Recursive lag/rolling üretimi çalıştı mı?", recursive_ok and history_equivalent, f"t+2–t+30 lag_1 önceki ham tahminle doğrulandı; V2 geçmiş-feature maksimum farkı {max_history_difference:.3e}"),
        ("Negatif raw tahmin sayısı kaç?", True, str(negative_count)),
        ("Clipped tahmin alanı üretildi mi?", clipped_ok, "Tüm değerler >=0 ve `max(raw,0)` eşitliği geçti"),
        ("Çıktı CSV dosyaları oluştu mu?", csv_ok, f"{len(expected_csv)}/{len(expected_csv)} beklenen CSV"),
        ("Grafikler oluştu mu?", figures_ok, f"{len(expected_figures)}/{len(expected_figures)} beklenen grafik"),
        ("Günlük toplam tabloda özel gün kolonları var mı?", daily_columns_ok, ", ".join(sorted(daily_special_columns))),
        ("Yılbaşı dönemi tablosunda olay kolonları var mı?", new_year_columns_ok, ", ".join(sorted(new_year_event_columns))),
        ("31 Aralık günlük toplamda yılbaşı arifesi özel günü mü?", daily_eve_ok, "`is_special_day=1`, `special_day_name=Yılbaşı Arifesi`, `holiday_name=none`"),
        ("1 Ocak günlük toplamda resmî tatil mi?", daily_new_year_ok, "`is_public_holiday=1`, `holiday_name=Yılbaşı`, `holiday_group=new_year`"),
        ("Resmî tatil ve özel gün ayrımı raporlarda açıklandı mı?", reporting_explanation_ok, "Üç rapor metninde kısa açıklama yer alıyor"),
    ]
    table = "\n".join(
        f"| {index} | {item} | **{'GEÇTİ' if passed else 'KALDI'}** | {detail} |"
        for index, (item, passed, detail) in enumerate(rows, start=1)
    )
    overall = all(passed for _, passed, _ in rows)
    return f"""
# 30 Günlük İleri Tahmin QA Raporu

| No | Kontrol | Sonuç | Kanıt / açıklama |
| ---: | --- | --- | --- |
{table}

## Ek Model Kontrolleri

- Model: **LightGBM**, seçilmiş V2 parametreleri kullanıldı.
- Model feature sayısı: **{model_feature_count}**.
- Eğitim kapsamı: train + validation + test dahil tüm gözlenen panel.
- Ana recursive seri: kırpılmamış `forecast_qty_raw`.
- 0'a kırpılmış seri yalnız operasyonel alternatif olarak üretildi.
- Model karşılaştırması veya gelecek dönem hata metriği hesaplanmadı.

## Genel QA Sonucu

**{'GEÇTİ' if overall else 'KALDI'}**
"""


def validate_outputs(forecast: pd.DataFrame, active_store_count: int) -> None:
    if len(FORECAST_DATES) != 30:
        raise RuntimeError("Tahmin ufku 30 gün değil.")
    if len(forecast) != active_store_count * 30:
        raise RuntimeError("Mağaza-gün tahmin satır sayısı beklenenden farklı.")
    if forecast[REQUIRED_FORECAST_COLUMNS].isna().any().any():
        nan_cols = forecast[REQUIRED_FORECAST_COLUMNS].columns[
            forecast[REQUIRED_FORECAST_COLUMNS].isna().any()
        ].tolist()
        raise RuntimeError(f"Zorunlu çıktı alanlarında NaN var: {nan_cols}")
    if not forecast["forecast_qty_clipped_0"].ge(0).all():
        raise RuntimeError("Clipped tahmin alanında negatif değer var.")
    if forecast.duplicated(["forecast_date", "store_id"]).any():
        raise RuntimeError("Tekrarlı forecast_date + store_id kaydı var.")


def calendar_summary_for_dates(dates: pd.Series) -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(dates).to_numpy(),
            "store_id": "summary",
            "county": "summary",
            "location_type": "summary",
            "record_grain_type": "summary",
        }
    )
    calendar = extend_forecast_calendar(rows).rename(columns={"date": "forecast_date"})
    columns = [
        "forecast_date", "day_name", "is_weekend", "is_new_year_eve",
        "is_public_holiday", "holiday_name", "holiday_group", "is_special_day",
        "special_day_name", "special_day_group", "pre_special_day_7d",
        "post_special_day_7d", "new_year_shopping_week", "pre_new_year_7d",
    ]
    return calendar[columns].sort_values("forecast_date").reset_index(drop=True)


def insert_reporting_note(text: str, marker: str) -> str:
    if REPORTING_CLARITY_NOTE in text:
        return text
    block = f"### Resmî Tatil ve Özel Gün Ayrımı\n\n{REPORTING_CLARITY_NOTE}\n\n"
    if marker and marker in text:
        return text.replace(marker, block + marker, 1)
    return text.rstrip() + "\n\n" + block


def revision_qa_appendix(
    base_qa: str,
    daily: pd.DataFrame,
    new_year_period: pd.DataFrame,
    report_texts: list[str],
) -> tuple[str, bool]:
    marker = "## Raporlama Netliği Revizyonu — Ek QA Kontrolleri"
    if marker in base_qa:
        base_qa = base_qa.split(marker, 1)[0].rstrip()
    daily_special_columns = {
        "is_special_day", "special_day_name", "special_day_group",
        "pre_special_day_7d", "post_special_day_7d",
    }
    new_year_event_columns = {
        "is_special_day", "special_day_name", "special_day_group", "is_new_year_eve",
        "is_public_holiday", "holiday_name", "holiday_group", "new_year_shopping_week",
        "pre_new_year_7d",
    }
    daily_columns_ok = daily_special_columns.issubset(daily.columns)
    new_year_columns_ok = new_year_event_columns.issubset(new_year_period.columns)
    eve = daily[daily["forecast_date"].eq(NEW_YEAR_EVE)]
    new_year = daily[daily["forecast_date"].eq(NEW_YEAR_DAY)]
    eve_ok = bool(
        len(eve) == 1
        and eve["is_new_year_eve"].eq(1).all()
        and eve["is_special_day"].eq(1).all()
        and eve["special_day_name"].eq("Yılbaşı Arifesi").all()
        and eve["special_day_group"].eq("new_year").all()
        and eve["holiday_name"].eq("none").all()
    )
    new_year_ok = bool(
        len(new_year) == 1
        and new_year["is_public_holiday"].eq(1).all()
        and new_year["holiday_name"].eq("Yılbaşı").all()
        and new_year["holiday_group"].eq("new_year").all()
    )
    explanation_ok = all(REPORTING_CLARITY_NOTE in text for text in report_texts)
    rows = [
        ("`daily_total_30day_forecast.csv` içinde özel gün kolonları var mı?", daily_columns_ok, ", ".join(sorted(daily_special_columns))),
        ("`new_year_period_forecast.csv` içinde özel gün/olay kolonları var mı?", new_year_columns_ok, ", ".join(sorted(new_year_event_columns))),
        ("31 Aralık günlük toplamda yılbaşı arifesi özel günü olarak açık mı?", eve_ok, "`is_special_day=1`, `special_day_name=Yılbaşı Arifesi`, `holiday_name=none`"),
        ("1 Ocak günlük toplamda resmî tatil olarak açık mı?", new_year_ok, "`is_public_holiday=1`, `holiday_name=Yılbaşı`, `holiday_group=new_year`"),
        ("31 Aralık'ın resmî tatil değil özel gün olduğu raporlarda açıklandı mı?", explanation_ok, "Üç raporda resmî tatil/özel gün ayrımı yer alıyor"),
    ]
    table = "\n".join(
        f"| {index} | {item} | **{'GEÇTİ' if passed else 'KALDI'}** | {detail} |"
        for index, (item, passed, detail) in enumerate(rows, start=12)
    )
    overall = all(passed for _, passed, _ in rows)
    appendix = f"""
{marker}

| No | Kontrol | Sonuç | Kanıt / açıklama |
| ---: | --- | --- | --- |
{table}

### Revizyon QA Sonucu

**{'GEÇTİ' if overall else 'KALDI'}**
"""
    return base_qa.rstrip() + "\n\n" + appendix.strip() + "\n", overall


def apply_reporting_revision() -> int:
    """Mevcut forecast tahminlerine dokunmadan günlük özet şemasını netleştirir."""
    output_dir = FINAL_OUTPUT_DIR
    if not output_dir.is_dir():
        print(f"HATA: {output_dir} bulunamadı; raporlama revizyonu uygulanamadı.", file=sys.stderr)
        return 2

    revision_time = datetime.now().astimezone()
    timestamp = revision_time.strftime("%Y%m%d_%H%M%S")
    backup_dir = output_dir / f"revision_backup_{timestamp}"
    staging_dir = Path(tempfile.mkdtemp(prefix=".forecast_reporting_revision_", dir=BASE_DIR))
    updated_output_files = [
        "daily_total_30day_forecast.csv",
        "new_year_period_forecast.csv",
        "30day_forecast_report.md",
        "new_year_forecast_analysis.md",
        "report_insert_30day_forecast_section.md",
        "30day_forecast_qa_report.md",
    ]
    source_before = snapshot_protected_sources()
    store_day_path = output_dir / "store_day_30day_forecast.csv"
    store_day_hash_before = sha256_file(store_day_path)

    try:
        missing = [name for name in updated_output_files if not (output_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Revize edilecek dosyalar eksik: {missing}")

        backup_dir.mkdir(parents=False, exist_ok=False)
        for name in updated_output_files:
            shutil.copy2(output_dir / name, backup_dir / name)

        daily = pd.read_csv(
            output_dir / "daily_total_30day_forecast.csv",
            encoding="utf-8-sig",
            parse_dates=["forecast_date"],
        )
        old_new_year = pd.read_csv(
            output_dir / "new_year_period_forecast.csv",
            encoding="utf-8-sig",
            parse_dates=["forecast_date"],
        )
        value_columns = [
            "forecast_date", "total_forecast_qty_raw", "total_forecast_qty_clipped_0", "store_count"
        ]
        daily_values_before = daily[value_columns].copy()
        new_year_values_before = old_new_year[value_columns].copy()

        calendar = calendar_summary_for_dates(daily["forecast_date"])
        calendar_columns = [col for col in calendar.columns if col != "forecast_date"]
        daily = daily.drop(columns=[col for col in calendar_columns if col in daily.columns])
        daily = daily.merge(calendar, on="forecast_date", how="left", validate="one_to_one")
        daily = daily.sort_values("forecast_date").reset_index(drop=True)
        new_year_period = daily[
            daily["forecast_date"].between(pd.Timestamp("2025-12-25"), pd.Timestamp("2026-01-03"))
        ].copy()

        if not daily[value_columns].equals(daily_values_before):
            raise RuntimeError("Günlük toplam tahmin değerleri revizyon sırasında değişti.")
        if not new_year_period[value_columns].reset_index(drop=True).equals(
            new_year_values_before.reset_index(drop=True)
        ):
            raise RuntimeError("Yılbaşı dönemi tahmin değerleri revizyon sırasında değişti.")

        report_names = [
            "30day_forecast_report.md",
            "new_year_forecast_analysis.md",
            "report_insert_30day_forecast_section.md",
        ]
        report_markers = {
            "30day_forecast_report.md": "## 7. Günlük Toplam Tahmin Bulguları",
            "new_year_forecast_analysis.md": "## Bulgular",
            "report_insert_30day_forecast_section.md": "Takvim bileşeninde",
        }
        report_texts = []
        for name in report_names:
            original = (output_dir / name).read_text(encoding="utf-8")
            revised = insert_reporting_note(original, report_markers[name])
            report_texts.append(revised)
            write_md(staging_dir, name, revised)

        old_qa = (output_dir / "30day_forecast_qa_report.md").read_text(encoding="utf-8")
        revised_qa, qa_passed = revision_qa_appendix(
            old_qa, daily, new_year_period, report_texts
        )
        if not qa_passed:
            raise RuntimeError("Yeni raporlama QA kontrollerinden en az biri başarısız.")

        save_csv(daily, staging_dir, "daily_total_30day_forecast.csv")
        save_csv(new_year_period, staging_dir, "new_year_period_forecast.csv")
        write_md(staging_dir, "30day_forecast_qa_report.md", revised_qa)

        eve = daily[daily["forecast_date"].eq(NEW_YEAR_EVE)].iloc[0]
        new_year = daily[daily["forecast_date"].eq(NEW_YEAR_DAY)].iloc[0]
        log = f"""
# 30 Günlük Forecast Raporlama Revizyon Logu

## Revizyon Bilgisi

- Revizyon tarihi/saati: **{revision_time.isoformat(timespec='seconds')}**
- Revizyon nedeni: 31 Aralık yılbaşı arifesinin resmî tatil olmamasına rağmen özel gün olarak kodlandığının günlük toplam tablolarda açıkça görülebilmesi.
- Revizyon öncesi yedek: `{backup_dir.name}/`
- QA sonucu: **GEÇTİ**

## Güncellenen Dosyalar

- `run_30day_recursive_forecast_lightgbm.py`
""" + "\n".join(f"- `{name}`" for name in updated_output_files) + f"""

## Değişmezlik Kontrolü

- Model yeniden fit edildi mi?: **Hayır**
- LightGBM parametreleri değişti mi?: **Hayır**
- Recursive tahmin mantığı değişti mi?: **Hayır**
- Mağaza-gün tahmin dosyasının SHA-256 değeri değişti mi?: **Hayır**
- Günlük/yılbaşı özetlerindeki tahmin miktarları değişti mi?: **Hayır**
- Değişiklik kapsamı: özel gün/olay raporlama kolonları, kısa akademik açıklamalar ve ek QA kontrolleri.

**Bu revizyon model tahminlerini veya nihai LightGBM sonucunu değiştirmemiştir; yalnızca yılbaşı arifesi ve özel gün kodlarının günlük toplam tablolarda daha açık görünmesi için raporlama kolonları eklenmiştir.**

## Ana Takvim Kontrolleri

- 2025-12-31: `is_new_year_eve={int(eve['is_new_year_eve'])}`, `is_special_day={int(eve['is_special_day'])}`, `special_day_name={eve['special_day_name']}`, `special_day_group={eve['special_day_group']}`, `holiday_name={eve['holiday_name']}`
- 2026-01-01: `is_public_holiday={int(new_year['is_public_holiday'])}`, `holiday_name={new_year['holiday_name']}`, `holiday_group={new_year['holiday_group']}`
"""
        write_md(staging_dir, "30day_forecast_revision_log.md", log)

        staged_daily = pd.read_csv(
            staging_dir / "daily_total_30day_forecast.csv",
            encoding="utf-8-sig",
            parse_dates=["forecast_date"],
        )
        staged_eve = staged_daily[staged_daily["forecast_date"].eq(NEW_YEAR_EVE)]
        staged_new_year = staged_daily[staged_daily["forecast_date"].eq(NEW_YEAR_DAY)]
        if not (
            len(staged_eve) == 1
            and staged_eve["is_special_day"].eq(1).all()
            and staged_eve["special_day_name"].eq("Yılbaşı Arifesi").all()
            and staged_eve["holiday_name"].eq("none").all()
            and len(staged_new_year) == 1
            and staged_new_year["is_public_holiday"].eq(1).all()
            and staged_new_year["holiday_name"].eq("Yılbaşı").all()
        ):
            raise RuntimeError("Staging yılbaşı takvim kontrolü başarısız.")

        if source_before != snapshot_protected_sources():
            raise RuntimeError("V1/V2 korunan kaynak veya çıktı dosyalarından biri değişti.")

        committed: list[str] = []
        try:
            for name in updated_output_files:
                os.replace(staging_dir / name, output_dir / name)
                committed.append(name)
            os.replace(
                staging_dir / "30day_forecast_revision_log.md",
                output_dir / "30day_forecast_revision_log.md",
            )
        except Exception:
            for name in committed:
                shutil.copy2(backup_dir / name, output_dir / name)
            raise

        store_day_hash_after = sha256_file(store_day_path)
        if store_day_hash_before != store_day_hash_after:
            raise RuntimeError("Mağaza-gün tahmin dosyası revizyon sırasında değişti.")
        if source_before != snapshot_protected_sources():
            raise RuntimeError("V1/V2 değişmezliği son kontrolde başarısız.")

        print("\n30 GÜNLÜK FORECAST RAPORLAMA REVİZYONU — SON ÖZET")
        print("* Revizyon tamamlandı mı? Evet")
        print("* Tahmin değerleri değiştirildi mi? Hayır")
        print("* Güncellenen dosyalar:")
        print("  - run_30day_recursive_forecast_lightgbm.py")
        for name in updated_output_files:
            print(f"  - outputs_30day_forecast/{name}")
        print("  - outputs_30day_forecast/30day_forecast_revision_log.md")
        print(f"* Revizyon öncesi yedek: outputs_30day_forecast/{backup_dir.name}/")
        print("* daily_total_30day_forecast.csv içinde 31 Aralık özel gün olarak görünüyor mu? Evet")
        print("* 1 Ocak resmî tatil olarak görünüyor mu? Evet")
        print("* QA geçti mi? Evet")
        print("* V1/V2 outputs klasörleri değiştirildi mi? Hayır; SHA-256 kontrolü geçti")
        return 0
    except Exception as exc:
        print(f"HATA: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def main() -> int:
    if FINAL_OUTPUT_DIR.exists():
        print(f"HATA: {FINAL_OUTPUT_DIR} zaten var; mevcut ileri tahmin çıktısının üzerine yazılmadı.", file=sys.stderr)
        return 2

    source_before = snapshot_protected_sources()
    staging_parent = Path(tempfile.mkdtemp(prefix=".outputs_30day_forecast_staging_", dir=BASE_DIR))
    output_dir = staging_parent / OUTPUT_NAME
    output_dir.mkdir(parents=True, exist_ok=False)

    try:
        print("[DATA] V2 paneli ve feature tablosu hazırlanıyor...")
        panel, features, checks = v2.build_panel_and_features()
        last_observed_date = panel["date"].max()
        if last_observed_date != pd.Timestamp("2025-12-24"):
            raise RuntimeError(f"Beklenmeyen son gözlem tarihi: {last_observed_date}")
        if len(v2.ALL_FEATURE_COLUMNS) != 95:
            raise RuntimeError("V2 model feature sayısı 95 değil.")

        active = panel[panel["date"].eq(last_observed_date)].copy()
        if active.empty:
            active = panel[panel["date"].between(base.TEST_START, base.TEST_END)].copy()
        active_store_ids = sorted(active["store_id"].dropna().unique().tolist())
        latest_static = (
            panel[panel["store_id"].isin(active_store_ids)]
            .sort_values(["store_id", "date"])
            .groupby("store_id", as_index=False)
            .tail(1)[["store_id", "county", "location_type", "record_grain_type"]]
            .sort_values("store_id")
            .reset_index(drop=True)
        )
        if len(latest_static) != len(active_store_ids):
            raise RuntimeError("Aktif mağaza statik bilgileri tamamlanamadı.")

        history_equivalent, max_history_difference = verify_history_equivalence(
            panel, features, active_store_ids
        )
        if not history_equivalent:
            raise RuntimeError("Recursive geçmiş feature hesabı V2 ile eşleşmiyor.")

        package_info = v2.ensure_booster_packages()
        if not package_info["lightgbm_installed"]:
            raise RuntimeError(f"LightGBM kullanılamıyor: {package_info['error_summary']}")
        print(f"[MODEL] {MODEL_NAME} tüm {len(features):,} gözlenen mağaza-gün ile fit ediliyor...")
        pipeline = v2.build_pipeline(MODEL_NAME, v2.ALL_FEATURE_COLUMNS, MODEL_PARAMS)
        pipeline.fit(features[v2.ALL_FEATURE_COLUMNS], features["net_sales_qty"])

        print(f"[FORECAST] {FORECAST_START:%Y-%m-%d} – {FORECAST_END:%Y-%m-%d}")
        forecast, feature_diagnostics = recursive_forecast(pipeline, panel, latest_static)
        validate_outputs(forecast, len(active_store_ids))
        tables = make_summary_tables(forecast)

        save_csv(forecast, output_dir, "store_day_30day_forecast.csv")
        save_csv(tables["daily"], output_dir, "daily_total_30day_forecast.csv")
        save_csv(tables["location"], output_dir, "location_type_30day_forecast.csv")
        save_csv(tables["store_total"], output_dir, "store_total_30day_forecast.csv")
        save_csv(tables["top10"], output_dir, "top10_stores_30day_forecast.csv")
        save_csv(tables["new_year_period"], output_dir, "new_year_period_forecast.csv")
        plot_outputs(tables, output_dir)

        findings = computed_findings(forecast, tables)
        write_md(output_dir, "new_year_forecast_analysis.md", build_new_year_analysis(findings))
        write_md(
            output_dir,
            "30day_forecast_report.md",
            build_forecast_report(findings, tables, len(features), len(active_store_ids)),
        )
        write_md(
            output_dir,
            "report_insert_30day_forecast_section.md",
            build_report_insert(findings, len(active_store_ids)),
        )
        write_md(
            output_dir,
            "30day_forecast_qa_report.md",
            build_qa_report(
                forecast,
                pipeline,
                output_dir,
                feature_diagnostics,
                history_equivalent,
                max_history_difference,
            ),
        )

        source_after = snapshot_protected_sources()
        if source_before != source_after:
            raise RuntimeError("Korunan V1/V2 kaynak veya çıktı dosyalarından biri değişti.")

        os.replace(output_dir, FINAL_OUTPUT_DIR)
        created_files = sorted(
            path.relative_to(FINAL_OUTPUT_DIR).as_posix()
            for path in FINAL_OUTPUT_DIR.rglob("*")
            if path.is_file()
        )
        warnings = [
            "Gelecek gerçekleşmeleri olmadığı için hata metriği hesaplanmadı.",
            "Recursive tahminde ufuk uzadıkça hata birikimi olabilir.",
            "Kampanya, stok, fiyat ve mağaza çalışma saati verileri yoktur.",
            "1 Ocak için mağazaların açık/kapalı durumu bilinmemektedir.",
        ]

        print("\n30 GÜNLÜK İLERİ TAHMİN — SON ÖZET")
        print(f"* Tahmin dönemi: {FORECAST_START:%Y-%m-%d} – {FORECAST_END:%Y-%m-%d}")
        print(f"* Tahmin yapılan mağaza sayısı: {len(active_store_ids)}")
        print(f"* Toplam tahmin satırı: {len(forecast)}")
        print(f"* Kullanılan model: {MODEL_NAME}")
        print(f"* 30 günlük toplam ham tahmin: {findings['raw_total']:,.2f}")
        print(f"* En yüksek tahminli gün: {pd.Timestamp(findings['peak_date']):%Y-%m-%d} ({findings['peak_value']:,.2f})")
        print(f"* 2025-12-31 tahmini: {findings['eve']:,.2f}")
        print(f"* 2026-01-01 tahmini: {findings['new_year']:,.2f}")
        print(f"* Yılbaşı haftası ortalaması: {findings['shopping_week_average']:,.2f}")
        print(f"* Normal gün ortalaması: {findings['normal_average']:,.2f}")
        print(f"* Negatif raw tahmin sayısı: {findings['negative_count']}")
        print(f"* Oluşturulan dosyalar ({len(created_files)}):")
        for filename in created_files:
            print(f"  - {filename}")
        print("* Uyarılar:")
        for warning in warnings:
            print(f"  - {warning}")
        print("* Mevcut outputs/ ve outputs_xgb_lgbm/ değiştirildi mi? Hayır; SHA-256 kontrolü geçti.")
        return 0
    except Exception as exc:
        print(f"HATA: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if staging_parent.exists():
            shutil.rmtree(staging_parent, ignore_errors=True)


if __name__ == "__main__":
    if "--reporting-revision" in sys.argv:
        raise SystemExit(apply_reporting_revision())
    raise SystemExit(main())
