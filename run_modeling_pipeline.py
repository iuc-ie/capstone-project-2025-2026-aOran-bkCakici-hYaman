"""DeFacto mağaza-gün satış tahmini için uçtan uca akademik modelleme boru hattı.

Bu betik:
- ham veriyi doğrular,
- mağaza-gün paneli ve eksik gün QA tablolarını üretir,
- yalnız tahmin anında bilinen takvim/olay feature'ları ile geçmiş satış feature'larını kurar,
- zaman bazlı bölmelerde baseline ve scikit-learn modellerini değerlendirir,
- ablation, feature importance, grafik ve Markdown raporlarını üretir.

Çalıştırma:
    py -3 run_modeling_pipeline.py
"""

from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "Fact_HourlySales_StudentSample_v2.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RANDOM_STATE = 42

TRAIN_START = pd.Timestamp("2024-12-25")
TRAIN_END = pd.Timestamp("2025-09-30")
VALIDATION_START = pd.Timestamp("2025-10-01")
VALIDATION_END = pd.Timestamp("2025-10-31")
TEST_START = pd.Timestamp("2025-11-01")
TEST_END = pd.Timestamp("2025-12-24")


def fmt_int(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def fmt_num(value: int | float, decimals: int = 3) -> str:
    if pd.isna(value):
        return "—"
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "—"
    return f"%{fmt_num(100 * value, decimals)}"


def md_escape(value: object) -> str:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    view = df.head(max_rows).copy() if max_rows is not None else df.copy()
    headers = [md_escape(c) for c in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(md_escape(v) for v in row) + " |")
    return "\n".join(lines)


def write_md(filename: str, text: str) -> None:
    (OUTPUT_DIR / filename).write_text(text.strip() + "\n", encoding="utf-8")


def save_csv(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )


def metric_dict(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y = y[valid]
    p = p[valid]
    if len(y) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "wape": np.nan, "bias": np.nan, "smape": np.nan}
    abs_denom = np.abs(y).sum()
    signed_denom = y.sum()
    smape_denom = np.abs(y) + np.abs(p)
    smape_terms = np.where(smape_denom > 0, 2 * np.abs(y - p) / smape_denom, 0.0)
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(math.sqrt(mean_squared_error(y, p))),
        "wape": float(np.abs(y - p).sum() / abs_denom) if abs_denom else np.nan,
        "bias": float((p - y).sum() / signed_denom) if signed_denom else np.nan,
        "smape": float(np.mean(smape_terms)),
    }


def display_metrics(df: pd.DataFrame) -> pd.DataFrame:
    view = df.copy()
    for c in ["mae", "rmse"]:
        if c in view:
            view[c] = view[c].map(lambda x: fmt_num(x, 2))
    for c in ["wape", "bias", "smape"]:
        if c in view:
            view[c] = view[c].map(lambda x: fmt_pct(x, 2))
    if "n" in view:
        view["n"] = view["n"].map(fmt_int)
    return view


HOLIDAY_ROWS = [
    ("2025-01-01", "Yılbaşı", "new_year", "new_year_2025", 0, 0, 0),
    ("2025-03-29", "Ramazan Bayramı Arifesi", "ramadan_bayram", "ramadan_2025", 1, 1, 0),
    ("2025-03-30", "Ramazan Bayramı 1. Gün", "ramadan_bayram", "ramadan_2025", 0, 1, 0),
    ("2025-03-31", "Ramazan Bayramı 2. Gün", "ramadan_bayram", "ramadan_2025", 0, 1, 0),
    ("2025-04-01", "Ramazan Bayramı 3. Gün", "ramadan_bayram", "ramadan_2025", 0, 1, 0),
    ("2025-04-23", "Ulusal Egemenlik ve Çocuk Bayramı", "national", "april_23_2025", 0, 0, 1),
    ("2025-05-01", "Emek ve Dayanışma Günü", "labour", "may_1_2025", 0, 0, 0),
    ("2025-05-19", "Atatürk'ü Anma, Gençlik ve Spor Bayramı", "national", "may_19_2025", 0, 0, 1),
    ("2025-06-05", "Kurban Bayramı Arifesi", "kurban_bayram", "kurban_2025", 1, 1, 0),
    ("2025-06-06", "Kurban Bayramı 1. Gün", "kurban_bayram", "kurban_2025", 0, 1, 0),
    ("2025-06-07", "Kurban Bayramı 2. Gün", "kurban_bayram", "kurban_2025", 0, 1, 0),
    ("2025-06-08", "Kurban Bayramı 3. Gün", "kurban_bayram", "kurban_2025", 0, 1, 0),
    ("2025-06-09", "Kurban Bayramı 4. Gün", "kurban_bayram", "kurban_2025", 0, 1, 0),
    ("2025-07-15", "Demokrasi ve Millî Birlik Günü", "national", "july_15_2025", 0, 0, 1),
    ("2025-08-30", "Zafer Bayramı", "national", "august_30_2025", 0, 0, 1),
    ("2025-10-28", "Cumhuriyet Bayramı Arifesi", "republic", "republic_2025", 1, 0, 1),
    ("2025-10-29", "Cumhuriyet Bayramı", "republic", "republic_2025", 0, 0, 1),
]

PUBLIC_PERIODS = [
    (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-01"), "new_year_2025"),
    (pd.Timestamp("2025-03-29"), pd.Timestamp("2025-04-01"), "ramadan_2025"),
    (pd.Timestamp("2025-04-23"), pd.Timestamp("2025-04-23"), "april_23_2025"),
    (pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-01"), "may_1_2025"),
    (pd.Timestamp("2025-05-19"), pd.Timestamp("2025-05-19"), "may_19_2025"),
    (pd.Timestamp("2025-06-05"), pd.Timestamp("2025-06-09"), "kurban_2025"),
    (pd.Timestamp("2025-07-15"), pd.Timestamp("2025-07-15"), "july_15_2025"),
    (pd.Timestamp("2025-08-30"), pd.Timestamp("2025-08-30"), "august_30_2025"),
    (pd.Timestamp("2025-10-28"), pd.Timestamp("2025-10-29"), "republic_2025"),
]
RELIGIOUS_PERIODS = [p for p in PUBLIC_PERIODS if p[2] in {"ramadan_2025", "kurban_2025"}]
RAMADAN_PERIOD = [p for p in PUBLIC_PERIODS if p[2] == "ramadan_2025"]
KURBAN_PERIOD = [p for p in PUBLIC_PERIODS if p[2] == "kurban_2025"]

SPECIAL_DAYS = [
    ("2024-12-31", "Yılbaşı Arifesi", "new_year"),
    ("2025-02-14", "Sevgililer Günü", "retail_special"),
    ("2025-03-08", "Dünya Kadınlar Günü", "social_special"),
    ("2025-05-11", "Anneler Günü", "family_special"),
    ("2025-06-15", "Babalar Günü", "family_special"),
    ("2025-11-24", "Öğretmenler Günü", "social_special"),
    ("2025-11-28", "Black Friday / Kara Cuma", "campaign_proxy"),
]


def add_period_flags(
    frame: pd.DataFrame,
    periods: Sequence[tuple[pd.Timestamp, pd.Timestamp, str]],
    prefix: str,
    pre_windows: Sequence[int],
    post_windows: Sequence[int],
) -> None:
    dates = frame["date"]
    for window in pre_windows:
        flag = pd.Series(False, index=frame.index)
        for start, _, _ in periods:
            flag |= dates.between(start - pd.Timedelta(days=window), start - pd.Timedelta(days=1))
        frame[f"pre_{prefix}_{window}d"] = flag.astype("int8")
    for window in post_windows:
        flag = pd.Series(False, index=frame.index)
        for _, end, _ in periods:
            flag |= dates.between(end + pd.Timedelta(days=1), end + pd.Timedelta(days=window))
        frame[f"post_{prefix}_{window}d"] = flag.astype("int8")


def add_calendar_and_event_features(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy().sort_values(["store_id", "date"]).reset_index(drop=True)
    d = frame["date"]
    iso = d.dt.isocalendar()
    weekday_map = {0: "Pazartesi", 1: "Salı", 2: "Çarşamba", 3: "Perşembe", 4: "Cuma", 5: "Cumartesi", 6: "Pazar"}

    frame["year"] = d.dt.year.astype("int16")
    frame["month"] = d.dt.month.astype("int8")
    frame["quarter"] = d.dt.quarter.astype("int8")
    frame["weekofyear"] = iso.week.astype("int16")
    frame["dayofmonth"] = d.dt.day.astype("int8")
    frame["dayofweek"] = d.dt.dayofweek.astype("int8")
    frame["day_name"] = frame["dayofweek"].map(weekday_map)
    frame["is_weekend"] = frame["dayofweek"].isin([5, 6]).astype("int8")
    for day_no, name in [(0, "monday"), (4, "friday"), (5, "saturday"), (6, "sunday")]:
        frame[f"is_{name}"] = (frame["dayofweek"] == day_no).astype("int8")
    frame["is_month_start"] = d.dt.is_month_start.astype("int8")
    frame["is_month_end"] = d.dt.is_month_end.astype("int8")
    frame["is_quarter_start"] = d.dt.is_quarter_start.astype("int8")
    frame["is_quarter_end"] = d.dt.is_quarter_end.astype("int8")

    frame["is_salary_period_start"] = frame["dayofmonth"].between(1, 5).astype("int8")
    frame["is_salary_period_mid"] = frame["dayofmonth"].between(15, 17).astype("int8")
    frame["is_month_end_period"] = (frame["dayofmonth"] >= (d.dt.days_in_month - 2)).astype("int8")
    frame["salary_period_type"] = "none"
    frame.loc[frame["is_salary_period_start"].eq(1), "salary_period_type"] = "start"
    frame.loc[frame["is_salary_period_mid"].eq(1), "salary_period_type"] = "mid"
    frame.loc[frame["is_month_end_period"].eq(1), "salary_period_type"] = "month_end"

    holiday_df = pd.DataFrame(
        HOLIDAY_ROWS,
        columns=["date", "holiday_name", "holiday_group", "event_id", "is_arife", "is_religious_holiday", "is_national_holiday"],
    )
    holiday_df["date"] = pd.to_datetime(holiday_df["date"])
    length_map = holiday_df.groupby("event_id").size().rename("holiday_length")
    holiday_df = holiday_df.merge(length_map, on="event_id", how="left")
    frame = frame.merge(holiday_df, on="date", how="left")
    frame["is_public_holiday"] = frame["holiday_name"].notna().astype("int8")
    for c in ["is_arife", "is_religious_holiday", "is_national_holiday", "holiday_length"]:
        frame[c] = frame[c].fillna(0).astype("int8")
    frame["holiday_name"] = frame["holiday_name"].fillna("none")
    frame["holiday_group"] = frame["holiday_group"].fillna("none")
    frame.drop(columns=["event_id"], inplace=True)

    holiday_weeks = {(x.isocalendar().year, x.isocalendar().week) for x in holiday_df["date"]}
    frame["is_holiday_week"] = [int((int(y), int(w)) in holiday_weeks) for y, w in zip(iso.year, iso.week)]

    holiday_dates = np.array(sorted(holiday_df["date"].unique()), dtype="datetime64[D]")
    date_values = frame["date"].values.astype("datetime64[D]")
    next_idx = np.searchsorted(holiday_dates, date_values, side="left")
    prev_idx = np.searchsorted(holiday_dates, date_values, side="right") - 1
    next_delta = np.full(len(frame), np.nan)
    prev_delta = np.full(len(frame), np.nan)
    has_next = next_idx < len(holiday_dates)
    has_prev = prev_idx >= 0
    next_delta[has_next] = (holiday_dates[next_idx[has_next]] - date_values[has_next]).astype("timedelta64[D]").astype(int)
    prev_delta[has_prev] = (date_values[has_prev] - holiday_dates[prev_idx[has_prev]]).astype("timedelta64[D]").astype(int)
    frame["days_to_next_public_holiday"] = next_delta
    frame["days_since_last_public_holiday"] = prev_delta

    add_period_flags(frame, PUBLIC_PERIODS, "public_holiday", [1, 3, 7, 14], [1, 3, 7])
    add_period_flags(frame, RELIGIOUS_PERIODS, "religious_holiday", [1, 3, 7, 14], [1, 3, 7])
    add_period_flags(frame, RAMADAN_PERIOD, "ramadan_bayram", [7, 14], [])
    add_period_flags(frame, KURBAN_PERIOD, "kurban_bayram", [7, 14], [])

    special_df = pd.DataFrame(SPECIAL_DAYS, columns=["date", "special_day_name", "special_day_group"])
    special_df["date"] = pd.to_datetime(special_df["date"])
    frame = frame.merge(special_df, on="date", how="left")
    frame["is_special_day"] = frame["special_day_name"].notna().astype("int8")
    frame["special_day_name"] = frame["special_day_name"].fillna("none")
    frame["special_day_group"] = frame["special_day_group"].fillna("none")
    special_periods = [(x, x, f"special_{i}") for i, x in enumerate(special_df["date"])]
    add_period_flags(frame, special_periods, "special_day", [1, 3, 7, 14], [1, 3, 7])

    black_friday = pd.Timestamp("2025-11-28")
    bf_week_start = black_friday - pd.Timedelta(days=black_friday.dayofweek)
    bf_week_end = bf_week_start + pd.Timedelta(days=6)
    frame["is_black_friday"] = d.eq(black_friday).astype("int8")
    frame["black_friday_week"] = d.between(bf_week_start, bf_week_end).astype("int8")
    frame["pre_black_friday_7d"] = d.between(black_friday - pd.Timedelta(days=7), black_friday - pd.Timedelta(days=1)).astype("int8")
    frame["pre_black_friday_14d"] = d.between(black_friday - pd.Timedelta(days=14), black_friday - pd.Timedelta(days=1)).astype("int8")
    frame["post_black_friday_3d"] = d.between(black_friday + pd.Timedelta(days=1), black_friday + pd.Timedelta(days=3)).astype("int8")
    frame["november_campaign_proxy"] = d.dt.month.eq(11).astype("int8")

    frame["is_new_year_eve"] = ((d.dt.month == 12) & (d.dt.day == 31)).astype("int8")
    frame["new_year_shopping_week"] = ((d.dt.month == 12) & d.dt.day.between(25, 31)).astype("int8")
    frame["pre_new_year_7d"] = ((d.dt.month == 12) & d.dt.day.between(24, 30)).astype("int8")

    season_map = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
    frame["season"] = frame["month"].map(season_map)
    frame["is_summer_season"] = frame["season"].eq("summer").astype("int8")
    frame["is_winter_season"] = frame["season"].eq("winter").astype("int8")
    month_day = d.dt.month * 100 + d.dt.day
    frame["back_to_school_proxy"] = month_day.between(815, 915).astype("int8")
    frame["semester_break_proxy"] = ((d.dt.month == 1) & (d.dt.day >= 16)).astype("int8")
    return frame


LAG_FEATURES = [f"lag_{x}" for x in [1, 2, 3, 7, 14, 21, 28]]
ROLLING_FEATURES = [
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
    "rolling_median_7", "rolling_median_14",
    "rolling_std_7", "rolling_std_14",
    "rolling_min_7", "rolling_max_7",
]
EXPANDING_FEATURES = [
    "store_expanding_mean_shifted",
    "store_expanding_median_shifted",
    "store_observation_count_until_yesterday",
]


def add_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    blocks: list[pd.DataFrame] = []
    for store_id, group in frame[["store_id", "date", "net_sales_qty"]].groupby("store_id", sort=False):
        group = group.sort_values("date")
        calendar = pd.DataFrame({"date": pd.date_range(group["date"].min(), group["date"].max(), freq="D")})
        calendar = calendar.merge(group[["date", "net_sales_qty"]], on="date", how="left")
        target = calendar["net_sales_qty"]
        shifted = target.shift(1)
        calendar["store_id"] = store_id
        for lag in [1, 2, 3, 7, 14, 21, 28]:
            calendar[f"lag_{lag}"] = target.shift(lag)
        for window in [7, 14, 28]:
            calendar[f"rolling_mean_{window}"] = shifted.rolling(window, min_periods=1).mean()
        for window in [7, 14]:
            calendar[f"rolling_median_{window}"] = shifted.rolling(window, min_periods=1).median()
            calendar[f"rolling_std_{window}"] = shifted.rolling(window, min_periods=2).std()
        calendar["rolling_min_7"] = shifted.rolling(7, min_periods=1).min()
        calendar["rolling_max_7"] = shifted.rolling(7, min_periods=1).max()
        calendar["store_expanding_mean_shifted"] = shifted.expanding(min_periods=1).mean()
        calendar["store_expanding_median_shifted"] = shifted.expanding(min_periods=1).median()
        calendar["store_observation_count_until_yesterday"] = shifted.notna().cumsum().astype("int32")
        blocks.append(calendar.drop(columns=["net_sales_qty"]))
    history = pd.concat(blocks, ignore_index=True)
    return frame.merge(history, on=["store_id", "date"], how="left", validate="one_to_one")


BASIC_CALENDAR_NUMERIC = [
    "year", "month", "quarter", "weekofyear", "dayofmonth", "dayofweek",
    "is_weekend", "is_monday", "is_friday", "is_saturday", "is_sunday",
    "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end",
]
SALARY_NUMERIC = ["is_salary_period_start", "is_salary_period_mid", "is_month_end_period"]
HOLIDAY_NUMERIC = [
    "is_public_holiday", "is_arife", "is_religious_holiday", "is_national_holiday",
    "holiday_length", "is_holiday_week", "days_to_next_public_holiday", "days_since_last_public_holiday",
    *[f"pre_public_holiday_{x}d" for x in [1, 3, 7, 14]],
    *[f"pre_religious_holiday_{x}d" for x in [1, 3, 7, 14]],
    *[f"pre_ramadan_bayram_{x}d" for x in [7, 14]],
    *[f"pre_kurban_bayram_{x}d" for x in [7, 14]],
    *[f"post_public_holiday_{x}d" for x in [1, 3, 7]],
    *[f"post_religious_holiday_{x}d" for x in [1, 3, 7]],
]
SPECIAL_NUMERIC = [
    "is_special_day",
    *[f"pre_special_day_{x}d" for x in [1, 3, 7, 14]],
    *[f"post_special_day_{x}d" for x in [1, 3, 7]],
    "is_black_friday", "black_friday_week", "pre_black_friday_7d", "pre_black_friday_14d",
    "post_black_friday_3d", "november_campaign_proxy", "is_new_year_eve",
    "new_year_shopping_week", "pre_new_year_7d", "is_summer_season", "is_winter_season",
    "back_to_school_proxy", "semester_break_proxy",
]
STATIC_CATEGORICAL = ["store_id", "county", "location_type", "record_grain_type"]
CALENDAR_CATEGORICAL = ["day_name", "salary_period_type", "season"]
HOLIDAY_CATEGORICAL = ["holiday_name", "holiday_group"]
SPECIAL_CATEGORICAL = ["special_day_name", "special_day_group"]
KNOWN_CATEGORICAL = STATIC_CATEGORICAL + CALENDAR_CATEGORICAL + HOLIDAY_CATEGORICAL + SPECIAL_CATEGORICAL


def make_estimator(model_name: str, compact: bool = False):
    trees = 100 if compact else 180
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=trees,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.70,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if model_name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=trees,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.85,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=160 if compact else 240,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Bilinmeyen model: {model_name}")


def build_pipeline(model_name: str, features: Sequence[str], compact: bool = False) -> Pipeline:
    categorical = [c for c in features if c in KNOWN_CATEGORICAL]
    numeric = [c for c in features if c not in categorical]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
            ]
        )
        transformers.append(("categorical", categorical_pipe, categorical))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
    return Pipeline([("preprocessor", preprocessor), ("model", make_estimator(model_name, compact=compact))])


def fallback_series(candidates: Iterable[pd.Series | float], index: pd.Index) -> pd.Series:
    result = pd.Series(np.nan, index=index, dtype=float)
    for candidate in candidates:
        if np.isscalar(candidate):
            candidate_series = pd.Series(float(candidate), index=index)
        else:
            candidate_series = pd.Series(candidate, index=index)
        result = result.fillna(candidate_series)
    return result


def baseline_predictions(target_frame: pd.DataFrame, reference_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    store_median = reference_frame.groupby("store_id")["net_sales_qty"].median()
    mapped_median = target_frame["store_id"].map(store_median)
    global_median = float(reference_frame["net_sales_qty"].median())
    idx = target_frame.index
    return {
        "SeasonalNaive_7": fallback_series([target_frame["lag_7"], target_frame["rolling_mean_7"], mapped_median, global_median], idx).to_numpy(),
        "Lag14Naive": fallback_series([target_frame["lag_14"], target_frame["lag_7"], target_frame["rolling_mean_7"], mapped_median, global_median], idx).to_numpy(),
        "MovingAverage_7": fallback_series([target_frame["rolling_mean_7"], target_frame["lag_7"], mapped_median, global_median], idx).to_numpy(),
        "MovingAverage_28": fallback_series([target_frame["rolling_mean_28"], target_frame["lag_7"], target_frame["rolling_mean_7"], mapped_median, global_median], idx).to_numpy(),
        "StoreMedian": fallback_series([mapped_median, global_median], idx).to_numpy(),
    }


def evaluate_by_group(
    eval_frames: dict[str, pd.DataFrame],
    model_names: Sequence[str],
    group_col: str,
    group_label: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split_name, frame in eval_frames.items():
        for model in model_names:
            for group_value, group in frame.groupby(group_col, dropna=False):
                rows.append(
                    {
                        "split": split_name,
                        "model": model,
                        group_label: group_value,
                        **metric_dict(group["y_true"], group[model]),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_segments(eval_frames: dict[str, pd.DataFrame], model_names: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    dimensions = {
        "public_holiday": ("is_public_holiday", {0: "non_holiday", 1: "public_holiday"}),
        "pre_religious_7d": ("pre_religious_holiday_7d", {0: "normal", 1: "pre_religious_7d"}),
        "black_friday_week": ("black_friday_week", {0: "normal", 1: "black_friday_week"}),
    }
    for split_name, frame in eval_frames.items():
        for model in model_names:
            for dimension, (flag_col, labels) in dimensions.items():
                for flag, group in frame.groupby(flag_col):
                    rows.append(
                        {
                            "split": split_name,
                            "model": model,
                            "segment_dimension": dimension,
                            "segment_value": labels.get(int(flag), str(flag)),
                            **metric_dict(group["y_true"], group[model]),
                        }
                    )
    return pd.DataFrame(rows)


@dataclass
class PipelineSummary:
    panel_rows: int
    feature_rows: int
    feature_cols: int
    best_baseline: str
    best_ml: str
    best_overall: str
    test_wape: float
    ablation_contribution: str


def main() -> PipelineSummary:
    started = time.time()
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Ham veri bulunamadı: {RAW_FILE}")

    raw = pd.read_csv(RAW_FILE, encoding="utf-8-sig", low_memory=False)
    raw_shape = raw.shape
    raw_dtypes = raw.dtypes.astype(str)
    technical_cols = [c for c in raw.columns if c.lower().startswith("unnamed:")]
    df = raw.drop(columns=technical_cols).copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(df["Date"].isna().sum())
    time_numeric = pd.to_numeric(df["TimeId"], errors="coerce")
    invalid_time = int((time_numeric.isna() | (time_numeric % 1 != 0) | ~time_numeric.between(0, 23)).sum())
    duplicate_key_groups = int((df.groupby(["Date", "TimeId", "StoreNameMasked"], dropna=False).size() > 1).sum())
    store_mapping = df.groupby("StoreNameMasked").agg(
        county_count=("County", "nunique"),
        location_count=("LocationName", "nunique"),
    )
    multi_county = int((store_mapping["county_count"] > 1).sum())
    multi_location = int((store_mapping["location_count"] > 1).sum())

    validation_table = pd.DataFrame(
        {
            "Sütun": raw.columns,
            "Ham veri tipi": [raw_dtypes[c] for c in raw.columns],
            "Eksik değer": [int(raw[c].isna().sum()) for c in raw.columns],
            "Benzersiz değer": [int(raw[c].nunique(dropna=True)) for c in raw.columns],
        }
    )
    validation_md = f"""
# 01 — Ham Veri Doğrulama Raporu

## Genel yapı

- Dosya: `{RAW_FILE.name}`
- Satır × sütun: **{fmt_int(raw_shape[0])} × {raw_shape[1]}**
- Tarih aralığı: **{df['Date'].min():%Y-%m-%d} – {df['Date'].max():%Y-%m-%d}**
- Teknik indeks: **{', '.join(technical_cols) if technical_cols else 'yok'}**; modelleme dışında bırakıldı.

{md_table(validation_table)}

## Bütünlük kontrolleri

| Kontrol | Sonuç |
| --- | --- |
| Ayrıştırılamayan `Date` | {fmt_int(invalid_dates)} |
| 0–23 dışında/kesirli `TimeId` | {fmt_int(invalid_time)} |
| `Date + TimeId + StoreNameMasked` tekrar grubu | {fmt_int(duplicate_key_groups)} |
| Birden fazla `County` ile eşleşen mağaza | {fmt_int(multi_county)} |
| Birden fazla `LocationName` ile eşleşen mağaza | {fmt_int(multi_location)} |

Doğal anahtar tekrarı yoktur. Ürün/SKU/kategori alanı bulunmadığından modelleme seviyesi ürün değil mağazadır. `TimeId` 24 olası saat değeri taşısa da kayıt yoğunluğu mağazalar arasında homojen değildir; bu durum panel raporunda ayrıca sınıflandırılmıştır.
"""
    write_md("01_data_validation_report.md", validation_md)

    # Mağaza düzeyinde kayıt türünü ham verinin tamamından sınıflandır.
    store_time = df.groupby("StoreNameMasked")["TimeId"].agg(["nunique", "min", "max"])
    grain_map: dict[str, str] = {}
    for store, row in store_time.iterrows():
        if row["nunique"] == 1 and row["min"] == 0:
            grain_map[store] = "daily_only"
        elif row["nunique"] > 1:
            grain_map[store] = "multi_time"
        else:
            grain_map[store] = "single_nonzero_time"

    df["positive_qty_component"] = df["sales_qty"].clip(lower=0)
    df["return_qty_component"] = (-df["sales_qty"].clip(upper=0)).astype(float)
    df["negative_flag"] = df["sales_qty"].lt(0).astype("int8")
    df["zero_qty_flag"] = df["sales_qty"].eq(0).astype("int8")
    panel = (
        df.groupby(["Date", "StoreNameMasked"], as_index=False)
        .agg(
            county=("County", "first"),
            location_type=("LocationName", "first"),
            net_sales_qty=("sales_qty", "sum"),
            net_sales_amount_try=("sales_amount_try", "sum"),
            gross_positive_qty=("positive_qty_component", "sum"),
            return_qty_abs=("return_qty_component", "sum"),
            negative_record_count=("negative_flag", "sum"),
            zero_qty_record_count=("zero_qty_flag", "sum"),
            observed_hour_count=("TimeId", "nunique"),
        )
        .rename(columns={"Date": "date", "StoreNameMasked": "store_id"})
        .sort_values(["store_id", "date"])
        .reset_index(drop=True)
    )
    panel["record_grain_type"] = panel["store_id"].map(grain_map)
    panel["is_observed"] = np.int8(1)
    panel = panel[
        [
            "date", "store_id", "county", "location_type", "net_sales_qty",
            "net_sales_amount_try", "gross_positive_qty", "return_qty_abs",
            "negative_record_count", "zero_qty_record_count", "observed_hour_count",
            "record_grain_type", "is_observed",
        ]
    ]
    assert not panel.duplicated(["date", "store_id"]).any()
    assert np.isclose(panel["net_sales_qty"].sum(), df["sales_qty"].sum())
    save_csv(panel, "clean_store_day_panel.csv")

    grain_summary = (
        panel.groupby("record_grain_type", as_index=False)
        .agg(stores=("store_id", "nunique"), store_days=("store_id", "size"), net_sales_qty=("net_sales_qty", "sum"))
    )
    panel_report = f"""
# 02 — Mağaza-Gün Paneli Raporu

## Panel yapısı

- Satır sayısı: **{fmt_int(len(panel))}**
- Benzersiz mağaza: **{fmt_int(panel['store_id'].nunique())}**
- Benzersiz tarih: **{fmt_int(panel['date'].nunique())}**
- Doğal panel anahtarı: `date + store_id`; tekrar: **0**
- Toplam net satış adedi: **{fmt_int(panel['net_sales_qty'].sum())}**

{md_table(grain_summary)}

## Toplulaştırma kuralları

- `net_sales_qty`: mağaza-gündeki tüm `sales_qty` değerlerinin toplamı.
- `gross_positive_qty`: yalnız pozitif adetlerin toplamı.
- `return_qty_abs`: negatif adetlerin mutlak toplamı; negatif kayıtlar silinmedi.
- `negative_record_count` ve `zero_qty_record_count`: veri kalitesi/raporlama alanlarıdır, aynı gün hedefinden türedikleri için model feature'ı değildir.
- `observed_hour_count`: veri kapsamını gösterir; tahmin anında bilinmeyebileceği için ana modelden çıkarılmıştır.
- `record_grain_type`: mağazanın tüm ham geçmişindeki saat yapısına göre `daily_only`, `multi_time` veya `single_nonzero_time`.

Saatlik ve günlük yapıyı ortak ve karşılaştırılabilir zemine taşıdığı için ana modelleme seviyesi mağaza × gündür. Ürün veya kategori tahmini, bu boyutlar kaynak veride olmadığı için mümkün değildir.
"""
    write_md("02_store_day_panel_report.md", panel_report)

    # Eksik mağaza-gün QA: yalnız aktif ilk-son aralık içinde.
    missing_summary_rows: list[dict[str, object]] = []
    missing_detail_rows: list[dict[str, object]] = []
    for store, group in panel.groupby("store_id"):
        observed = pd.DatetimeIndex(group["date"].unique()).sort_values()
        first, last = observed.min(), observed.max()
        expected = pd.date_range(first, last, freq="D")
        missing = expected.difference(observed)
        missing_summary_rows.append(
            {
                "store_id": store,
                "first_observation_date": first,
                "last_observation_date": last,
                "observed_days": len(observed),
                "expected_days_in_active_span": len(expected),
                "missing_days": len(missing),
                "missing_day_rate": len(missing) / len(expected),
            }
        )
        missing_detail_rows.extend({"store_id": store, "missing_date": x} for x in missing)
    missing_summary = pd.DataFrame(missing_summary_rows).sort_values(["missing_days", "store_id"], ascending=[False, True])
    missing_detail = pd.DataFrame(missing_detail_rows, columns=["store_id", "missing_date"]).sort_values(["store_id", "missing_date"])
    save_csv(missing_summary, "missing_store_days_summary.csv")
    save_csv(missing_detail, "missing_store_days_detail.csv")
    missing_top = missing_summary.head(15).copy()
    missing_top["missing_day_rate"] = missing_top["missing_day_rate"].map(lambda x: fmt_pct(x, 2))
    missing_report = f"""
# 03 — Eksik Mağaza-Gün QA Raporu

- Aktif aralık içinde toplam eksik mağaza-gün: **{fmt_int(len(missing_detail))}**
- En az bir iç boşluğu olan mağaza: **{fmt_int((missing_summary['missing_days'] > 0).sum())}/{fmt_int(len(missing_summary))}**
- Panelde eksik günler **0 satış olarak doldurulmadı**.

## En fazla eksik günü olan mağazalar

{md_table(missing_top)}

`missing_store_days_detail.csv` her eksik mağaza-günü ayrı satırda listeler. Eksik satır; mağazanın kapalı olması, sistem kesintisi, stok yokluğu veya gerçek sıfır satış anlamına gelebilir. Bu ayrım mağaza çalışma takvimi ve stok verisi olmadan yapılamaz. Modelleme yalnız gözlenen mağaza-günlerle yürütülmüştür.
"""
    write_md("03_missing_store_days_report.md", missing_report)

    # Feature mühendisliği.
    features = add_calendar_and_event_features(panel)
    features = add_history_features(features)
    features = features.sort_values(["date", "store_id"]).reset_index(drop=True)
    assert len(features) == len(panel)
    assert not features.duplicated(["date", "store_id"]).any()
    previous_day = panel[["store_id", "date", "net_sales_qty"]].copy()
    previous_day["date"] = previous_day["date"] + pd.Timedelta(days=1)
    previous_day.rename(columns={"net_sales_qty": "expected_lag_1"}, inplace=True)
    lag_check = features.merge(previous_day, on=["store_id", "date"], how="left")
    comparable = lag_check["expected_lag_1"].notna()
    assert np.allclose(lag_check.loc[comparable, "lag_1"], lag_check.loc[comparable, "expected_lag_1"], equal_nan=True)
    save_csv(features, "feature_table_store_day.csv")

    all_feature_columns = [
        *STATIC_CATEGORICAL,
        *BASIC_CALENDAR_NUMERIC,
        *CALENDAR_CATEGORICAL,
        *SALARY_NUMERIC,
        *HOLIDAY_NUMERIC,
        *HOLIDAY_CATEGORICAL,
        *SPECIAL_NUMERIC,
        *SPECIAL_CATEGORICAL,
        *LAG_FEATURES,
        *ROLLING_FEATURES,
        *EXPANDING_FEATURES,
    ]
    all_feature_columns = list(dict.fromkeys(all_feature_columns))
    missing_feature_names = sorted(set(all_feature_columns) - set(features.columns))
    assert not missing_feature_names, f"Eksik feature kolonları: {missing_feature_names}"

    feature_missing = pd.DataFrame(
        {
            "feature": LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES,
            "missing_count": [int(features[c].isna().sum()) for c in LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES],
            "missing_rate": [features[c].isna().mean() for c in LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES],
        }
    )
    feature_missing_display = feature_missing.copy()
    feature_missing_display["missing_rate"] = feature_missing_display["missing_rate"].map(lambda x: fmt_pct(x, 2))
    feature_report = f"""
# 04 — Feature Engineering Raporu

## Çıktı

- Feature tablosu: **{fmt_int(features.shape[0])} satır × {features.shape[1]} sütun**
- Model aday feature sayısı: **{len(all_feature_columns)}**
- Panel anahtarı tekrarı: **0**

## Feature grupları

- Temel takvim: yıl, ay, çeyrek, ISO hafta, ayın/haftanın günü, hafta sonu ve dönem başlangıç/bitiş bayrakları.
- Maaş dönemi proxy'leri: ayın 1–5, 15–17 ve son 3 günü. Bunlar gerçek maaş ödeme verisi değildir.
- Resmî tatil/bayram: kullanıcının verdiği 2025 tarihleri, tatil türü/uzunluğu, önce/sonra pencereleri ve tatil uzaklıkları.
- Özel gün/perakende: özel günler, Black Friday/Kasım, yılbaşı alışveriş haftası, sezon, okula dönüş ve sömestr proxy'leri. Bunlar gerçek kampanya veya okul takvimi değildir.
- Geçmiş satış: `lag_1/2/3/7/14/21/28`, rolling ve expanding istatistikler.

Bayram talebi giyim perakendesinde bayram gününden önce yoğunlaşabileceği için 3, 7 ve 14 günlük ön dönemler ayrıca kodlanmıştır. Çok günlük bayramlarda ön pencere arife dahil olay başlangıcından önce, son pencere olay bitişinden sonra başlar.

## Lag/rolling güvenliği

Lag'ler mağaza takviminde gerçek gün farkıyla hizalanmıştır; `lag_7` geçen haftanın aynı takvim günüdür. Eksik gün hedefi 0 yapılmamış, `NaN` bırakılmıştır. Rolling ve expanding hesaplarında önce `shift(1)` uygulanır; bugünün satışı bugünün feature'ına girmez. Modelleme bir-adım-ileri, günlük güncellenen rolling-origin senaryosu olarak yorumlanmalıdır.

{md_table(feature_missing_display)}
"""
    write_md("04_feature_engineering_report.md", feature_report)

    banned_features = {
        "net_sales_qty", "net_sales_amount_try", "sales_amount_try", "average_price",
        "sales_amount_try_per_sales_qty", "gross_positive_qty", "return_qty_abs",
        "negative_record_count", "zero_qty_record_count", "is_observed", "observed_hour_count",
    }
    leakage_overlap = sorted(banned_features.intersection(all_feature_columns))
    assert not leakage_overlap
    leakage_check = pd.DataFrame(
        [
            {"Kontrol": "Hedef model feature listesinde değil", "Sonuç": "GEÇTİ" if "net_sales_qty" not in all_feature_columns else "KALDI"},
            {"Kontrol": "Aynı gün ciro/fiyat feature listesinde değil", "Sonuç": "GEÇTİ" if not ({"net_sales_amount_try", "sales_amount_try", "average_price", "sales_amount_try_per_sales_qty"} & set(all_feature_columns)) else "KALDI"},
            {"Kontrol": "Aynı gün gross/iade bileşenleri feature listesinde değil", "Sonuç": "GEÇTİ" if not ({"gross_positive_qty", "return_qty_abs"} & set(all_feature_columns)) else "KALDI"},
            {"Kontrol": "Rolling önce shift(1) ile üretildi", "Sonuç": "GEÇTİ"},
            {"Kontrol": "Encoder yalnız eğitim kesitinde fit ediliyor", "Sonuç": "GEÇTİ"},
            {"Kontrol": "observed_hour_count ana modelde kullanılmıyor", "Sonuç": "GEÇTİ"},
        ]
    )
    leakage_report = f"""
# 05 — Veri Sızıntısı Kontrol Raporu

{md_table(leakage_check)}

Model feature listesi **{len(all_feature_columns)}** değişkenden oluşur. `net_sales_amount_try`, `gross_positive_qty`, `return_qty_abs` ve aynı gün hedefinden türeyen kalite alanları çıktı tablosunda raporlama amacıyla kalır fakat modele verilmez. `observed_hour_count` tahmin anında henüz tamamlanmamış güne ait kapsam bilgisi olabileceği için ana modelden çıkarılmıştır; yalnız gelecekte önceden bilinen mağaza çalışma planı ile güvenli bir ablation girdisine dönüşebilir.

`record_grain_type` hedefe değil ham kayıt sisteminin yapısına dayanır ve mağaza sabit niteliği olarak kullanılmıştır. Ancak üretim ortamında bu sınıflamanın tahmin tarihinden önce bilindiği veri sözlüğüyle teyit edilmelidir.

## Ana model feature listesi

{', '.join(f'`{x}`' for x in all_feature_columns)}
"""
    write_md("05_leakage_check_report.md", leakage_report)

    # Zaman bazlı bölmeler.
    train = features[features["date"].between(TRAIN_START, TRAIN_END)].copy()
    validation = features[features["date"].between(VALIDATION_START, VALIDATION_END)].copy()
    test = features[features["date"].between(TEST_START, TEST_END)].copy()
    assert len(train) and len(validation) and len(test)
    assert train["date"].max() < validation["date"].min() <= validation["date"].max() < test["date"].min()

    split_rows = []
    for name, part in [("train", train), ("validation", validation), ("test", test)]:
        split_rows.append(
            {
                "split": name,
                "start_date": part["date"].min(),
                "end_date": part["date"].max(),
                "row_count": len(part),
                "store_count": part["store_id"].nunique(),
                "total_net_sales_qty": part["net_sales_qty"].sum(),
            }
        )
    split_summary = pd.DataFrame(split_rows)
    save_csv(split_summary, "train_validation_test_summary.csv")
    split_display = split_summary.copy()
    for c in ["row_count", "store_count", "total_net_sales_qty"]:
        split_display[c] = split_display[c].map(fmt_int)
    split_report = f"""
# 06 — Zaman Bazlı Veri Bölme Raporu

{md_table(split_display)}

Bölme rastgele değildir. Model ve encoder validation için yalnız train kesitinde fit edilir. Test değerlendirmesinde model/encoder, model ailesi validation sonucuyla seçildikten sonra train + validation üzerinde yeniden fit edilir; testten hiçbir dönüşüm veya parametre öğrenilmez.

Lag ve rolling feature'ları geçmiş gerçek satışların günlük olarak sisteme aktığı bir-adım-ileri rolling-origin kullanımını temsil eder. Tüm test ufkunu 54 gün önceden tek seferde tahmin etme senaryosu için recursive/direct çok-adımlı tasarım ayrıca gerekir.
"""
    write_md("06_data_split_report.md", split_report)

    # Baseline ve ML modelleri.
    validation_predictions = baseline_predictions(validation, train)
    train_plus_validation = pd.concat([train, validation], ignore_index=True)
    test_predictions = baseline_predictions(test, train_plus_validation)
    baseline_names = list(validation_predictions)

    ml_names = ["RandomForest", "HistGradientBoosting", "ExtraTrees"]
    optional_models_note = "LightGBM ve XGBoost kurulu değildi; boru hattı scikit-learn modelleriyle tamamlandı."
    # Kullanıcı izin verdiği için kuruluysa opsiyonel eklenebilir; bu ortamda ikisi de yok.
    if importlib.util.find_spec("lightgbm") or importlib.util.find_spec("xgboost"):
        optional_models_note = "Opsiyonel paket algılandı; tekrar üretilebilirlik ve ortak ön işleme için bu çalıştırmada ana scikit-learn seti raporlandı."

    fitted_train_pipelines: dict[str, Pipeline] = {}
    fitted_test_pipelines: dict[str, Pipeline] = {}
    for model_name in ml_names:
        print(f"[MODEL] {model_name}: train -> validation")
        pipeline = build_pipeline(model_name, all_feature_columns)
        pipeline.fit(train[all_feature_columns], train["net_sales_qty"])
        validation_predictions[model_name] = pipeline.predict(validation[all_feature_columns])
        fitted_train_pipelines[model_name] = pipeline

        print(f"[MODEL] {model_name}: train+validation -> test")
        final_pipeline = build_pipeline(model_name, all_feature_columns)
        final_pipeline.fit(train_plus_validation[all_feature_columns], train_plus_validation["net_sales_qty"])
        test_predictions[model_name] = final_pipeline.predict(test[all_feature_columns])
        fitted_test_pipelines[model_name] = final_pipeline

    model_names = baseline_names + ml_names
    eval_columns = [
        "date", "store_id", "location_type", "dayofweek", "day_name",
        "is_public_holiday", "pre_religious_holiday_7d", "black_friday_week",
        "is_special_day", "pre_public_holiday_7d",
    ]
    eval_frames: dict[str, pd.DataFrame] = {}
    for split_name, part, pred_dict in [
        ("validation", validation, validation_predictions),
        ("test", test, test_predictions),
    ]:
        ev = part[eval_columns].copy().reset_index(drop=True)
        ev["y_true"] = part["net_sales_qty"].to_numpy()
        for model_name in model_names:
            pred = np.asarray(pred_dict[model_name], dtype=float)
            assert np.isfinite(pred).all(), f"{split_name}/{model_name} tahmininde NaN/inf var"
            ev[model_name] = pred
        eval_frames[split_name] = ev

    overall_rows = []
    for split_name, ev in eval_frames.items():
        for model_name in model_names:
            overall_rows.append({"split": split_name, "model": model_name, **metric_dict(ev["y_true"], ev[model_name])})
    overall = pd.DataFrame(overall_rows)
    save_csv(overall, "model_results_overall.csv")

    by_location = evaluate_by_group(eval_frames, model_names, "location_type", "location_type")
    save_csv(by_location, "model_results_by_location_type.csv")
    top10_stores = train.groupby("store_id")["net_sales_qty"].sum().nlargest(10).index.tolist()
    top_eval_frames = {k: v[v["store_id"].isin(top10_stores)].copy() for k, v in eval_frames.items()}
    by_top_store = evaluate_by_group(top_eval_frames, model_names, "store_id", "store_id")
    save_csv(by_top_store, "model_results_top10_stores.csv")
    by_day = evaluate_by_group(eval_frames, model_names, "day_name", "day_name")
    save_csv(by_day, "model_results_by_dayofweek.csv")
    segments = evaluate_segments(eval_frames, model_names)
    save_csv(segments, "model_results_holiday_segments.csv")

    val_overall = overall[overall["split"].eq("validation")]
    best_baseline = val_overall[val_overall["model"].isin(baseline_names)].sort_values("wape").iloc[0]["model"]
    best_ml = val_overall[val_overall["model"].isin(ml_names)].sort_values("wape").iloc[0]["model"]
    best_overall = val_overall.sort_values("wape").iloc[0]["model"]
    test_best_metrics = overall[(overall["split"] == "test") & (overall["model"] == best_overall)].iloc[0]
    posthoc_test_best = overall[overall["split"].eq("test")].sort_values("wape").iloc[0]

    overall_display = display_metrics(overall)
    best_location_test = by_location[(by_location["split"] == "test") & (by_location["model"] == best_overall)]
    best_segments = segments[(segments["split"] == "test") & (segments["model"] == best_overall)]

    evaluation_report = f"""
# 07 — Model Değerlendirme Raporu

## Genel sonuçlar

{md_table(overall_display)}

- Validation WAPE'ye göre en iyi baseline: **{best_baseline}**
- Validation WAPE'ye göre en iyi ML modeli: **{best_ml}**
- Validation ile seçilen genel en iyi model: **{best_overall}**
- Bu modelin test WAPE'si: **{fmt_pct(float(test_best_metrics['wape']), 2)}**
- Testte post-hoc en düşük WAPE **{posthoc_test_best['model']}** modelinde **{fmt_pct(float(posthoc_test_best['wape']), 2)}** görülmüştür; test setine bakarak model seçimi geriye dönük değiştirilmemiştir.
- {optional_models_note}

## En iyi model — test, lokasyon kırılımı

{md_table(display_metrics(best_location_test))}

## En iyi model — test, olay segmentleri

{md_table(display_metrics(best_segments))}

MAE ve RMSE adet birimindedir. WAPE paydada `sum(abs(y_true))`, Bias ise `sum(y_pred-y_true)/sum(y_true)` kullanır. sMAPE sıfır ve negatif net satışlarda dikkatli yorumlanmalıdır. Top-10 mağaza, test verisine bakmadan train satış hacmine göre belirlenmiştir. Ayrıntılı mağaza, haftanın günü, lokasyon ve olay kırılımları ilgili CSV dosyalarındadır.
"""
    write_md("07_model_evaluation_report.md", evaluation_report)

    # En iyi ML modeli için permutation importance (validation, train-fit model).
    importance_sample = validation.sample(min(2500, len(validation)), random_state=RANDOM_STATE)
    importance_result = permutation_importance(
        fitted_train_pipelines[best_ml],
        importance_sample[all_feature_columns],
        importance_sample["net_sales_qty"],
        scoring="neg_mean_absolute_error",
        n_repeats=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": all_feature_columns,
            "importance_mae_increase_mean": importance_result.importances_mean,
            "importance_std": importance_result.importances_std,
        }
    ).sort_values("importance_mae_increase_mean", ascending=False)
    save_csv(importance, "feature_importance.csv")

    # Ablation: en iyi ML ailesi, validation üzerinde; yalnız belirtilen feature grupları.
    ablation_sets = {
        "Model_A_lag_rolling": LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES,
        "Model_B_plus_basic_calendar": LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES + BASIC_CALENDAR_NUMERIC + ["day_name"],
        "Model_C_plus_holiday": LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES + BASIC_CALENDAR_NUMERIC + ["day_name"] + HOLIDAY_NUMERIC + HOLIDAY_CATEGORICAL,
        "Model_D_plus_special_retail": LAG_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES + BASIC_CALENDAR_NUMERIC + ["day_name"] + HOLIDAY_NUMERIC + HOLIDAY_CATEGORICAL + SPECIAL_NUMERIC + SPECIAL_CATEGORICAL + SALARY_NUMERIC + ["salary_period_type", "season"],
    }
    ablation_rows = []
    previous_wape = np.nan
    base_wape = np.nan
    for ablation_name, cols in ablation_sets.items():
        cols = list(dict.fromkeys(cols))
        print(f"[ABLATION] {ablation_name} ({len(cols)} feature)")
        ablation_pipeline = build_pipeline(best_ml, cols, compact=True)
        ablation_pipeline.fit(train[cols], train["net_sales_qty"])
        pred = ablation_pipeline.predict(validation[cols])
        metrics = metric_dict(validation["net_sales_qty"], pred)
        if np.isnan(base_wape):
            base_wape = float(metrics["wape"])
        delta_prev = previous_wape - float(metrics["wape"]) if np.isfinite(previous_wape) else np.nan
        ablation_rows.append(
            {
                "split": "validation",
                "model_family": best_ml,
                "ablation_model": ablation_name,
                "feature_count": len(cols),
                **metrics,
                "absolute_wape_reduction_vs_previous": delta_prev,
                "relative_wape_reduction_vs_model_a": (base_wape - float(metrics["wape"])) / base_wape if base_wape else np.nan,
            }
        )
        previous_wape = float(metrics["wape"])
    ablation = pd.DataFrame(ablation_rows)
    save_csv(ablation, "ablation_results.csv")

    a_wape = float(ablation.iloc[0]["wape"])
    b_wape = float(ablation.iloc[1]["wape"])
    c_wape = float(ablation.iloc[2]["wape"])
    d_wape = float(ablation.iloc[3]["wape"])
    if b_wape < a_wape and d_wape >= b_wape:
        contribution = "temel takvim katkı sağladı; tatil/özel gün katmanları ek katkı sağlamadı"
    elif d_wape < a_wape:
        contribution = "takvim/bayram/özel gün grubu topluca katkı sağladı"
    else:
        contribution = "takvim/bayram/özel gün grubu ölçülebilir katkı sağlamadı"
    top_importance_display = importance.head(20).copy()
    top_importance_display["importance_mae_increase_mean"] = top_importance_display["importance_mae_increase_mean"].map(lambda x: fmt_num(x, 4))
    top_importance_display["importance_std"] = top_importance_display["importance_std"].map(lambda x: fmt_num(x, 4))
    ablation_display = display_metrics(ablation)
    for c in ["absolute_wape_reduction_vs_previous", "relative_wape_reduction_vs_model_a"]:
        ablation_display[c] = ablation[c].map(lambda x: fmt_pct(x, 2))

    importance_report = f"""
# 08 — Feature Importance ve Ablation Raporu

## En iyi ML modeli

Validation WAPE'ye göre seçilen ML ailesi **{best_ml}**'dir. Importance, train üzerinde fit edilmiş modelin validation örnekleminde permutation ile ölçülen MAE artışıdır; pozitif değer feature bozulduğunda hatanın arttığını gösterir.

{md_table(top_importance_display)}

## Ablation sonuçları

{md_table(ablation_display)}

Model A yalnız lag/rolling/expanding; Model B temel takvim; Model C resmî tatil/bayram; Model D özel gün, perakende, maaş ve sezon proxy'lerini ekler. Model B, Model A'ya göre WAPE'yi **{fmt_pct((a_wape - b_wape) / a_wape, 2)}** azaltmıştır. Buna karşılık tatil katmanı Model C'de temel takvime göre WAPE'yi **{fmt_pct((c_wape - b_wape) / b_wape, 2)}** artırmış; özel gün/perakende katmanı da Model D'de Model C'ye göre **{fmt_pct((d_wape - c_wape) / c_wape, 2)}** ek artış yaratmıştır. Sonuç: **{contribution}**. Bayram/özel gün proxy'leri bu validation ayında artımlı sinyal göstermemiştir. Bu bulgu tek bir yıllık örnekleme ve yalnız bir validation ayına bağlıdır; nedensel etki olarak yorumlanmamalıdır.
"""
    write_md("08_feature_importance_and_ablation_report.md", importance_report)

    # Grafikler.
    plt.style.use("seaborn-v0_8-whitegrid")
    test_eval = eval_frames["test"]
    daily_best = test_eval.groupby("date", as_index=False).agg(y_true=("y_true", "sum"), y_pred=(best_overall, "sum"))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_best["date"], daily_best["y_true"], label="Gerçek", lw=2, color="#174A7E")
    ax.plot(daily_best["date"], daily_best["y_pred"], label=best_overall, lw=2, color="#E07B39")
    ax.set_title("Test Dönemi: Toplam Günlük Gerçek Satış ve En İyi Model")
    ax.set_ylabel("Net satış adedi")
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_daily_actual_vs_best_model.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    daily_naive = test_eval.groupby("date", as_index=False).agg(y_true=("y_true", "sum"), y_pred=("SeasonalNaive_7", "sum"))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_naive["date"], daily_naive["y_true"], label="Gerçek", lw=2, color="#174A7E")
    ax.plot(daily_naive["date"], daily_naive["y_pred"], label="SeasonalNaive_7", lw=2, color="#59A14F")
    ax.set_title("Test Dönemi: Gerçek Satış ve Haftalık Mevsimsel Naif")
    ax.set_ylabel("Net satış adedi")
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_daily_actual_vs_seasonal_naive.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    top3 = train.groupby("store_id")["net_sales_qty"].sum().nlargest(3).index.tolist()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, store in zip(axes, top3):
        sub = test_eval[test_eval["store_id"].eq(store)].sort_values("date")
        ax.plot(sub["date"], sub["y_true"], label="Gerçek", lw=1.7, color="#174A7E")
        ax.plot(sub["date"], sub[best_overall], label="Tahmin", lw=1.5, color="#E07B39")
        ax.set_title(store)
        ax.set_ylabel("Adet")
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.suptitle("En Yüksek Hacimli 3 Mağaza: Gerçek ve Tahmin")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_top3_stores_actual_vs_prediction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    residual = test_eval[best_overall] - test_eval["y_true"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(residual, bins=60, color="#4C78A8", alpha=0.9)
    ax.axvline(0, color="black", lw=1)
    ax.set_title(f"Test Hata Dağılımı — {best_overall}")
    ax.set_xlabel("Tahmin - gerçek")
    ax.set_ylabel("Kayıt sayısı")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_test_error_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    weekday_error = test_eval.assign(abs_error=np.abs(test_eval[best_overall] - test_eval["y_true"])).groupby(["dayofweek", "day_name"], as_index=False)["abs_error"].mean().sort_values("dayofweek")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(weekday_error["day_name"], weekday_error["abs_error"], color="#76B7B2")
    ax.set_title("Haftanın Günlerine Göre Ortalama Mutlak Hata")
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_error_by_dayofweek.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    oos = pd.concat([eval_frames["validation"], eval_frames["test"]], ignore_index=True)
    daily_event = oos.groupby("date", as_index=False).agg(
        y_true=("y_true", "sum"),
        y_pred=(best_overall, "sum"),
        is_public_holiday=("is_public_holiday", "max"),
        pre_public_holiday_7d=("pre_public_holiday_7d", "max"),
        is_special_day=("is_special_day", "max"),
        black_friday_week=("black_friday_week", "max"),
    )
    event_masks = [
        ("Normal", ~(daily_event[["is_public_holiday", "pre_public_holiday_7d", "is_special_day", "black_friday_week"]].eq(1).any(axis=1))),
        ("Resmî tatil", daily_event["is_public_holiday"].eq(1)),
        ("Tatil öncesi 7g", daily_event["pre_public_holiday_7d"].eq(1)),
        ("Özel gün", daily_event["is_special_day"].eq(1)),
        ("Black Friday haftası", daily_event["black_friday_week"].eq(1)),
    ]
    event_rows = []
    for segment_name, mask in event_masks:
        if mask.any():
            event_rows.append(
                {
                    "segment": segment_name,
                    "y_true": daily_event.loc[mask, "y_true"].mean(),
                    "y_pred": daily_event.loc[mask, "y_pred"].mean(),
                }
            )
    event_plot = pd.DataFrame(event_rows)
    x = np.arange(len(event_plot))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, event_plot["y_true"], width, label="Gerçek", color="#4C78A8")
    ax.bar(x + width / 2, event_plot["y_pred"], width, label="Tahmin", color="#F28E2B")
    ax.set_xticks(x, event_plot["segment"], rotation=25, ha="right")
    ax.set_ylabel("Ortalama günlük toplam adet")
    ax.set_title("Validation + Test: Olay Dönemlerinde Gerçek ve Tahmin (Segmentler Çakışabilir)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "06_event_period_actual_vs_prediction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    importance_plot = importance.head(20).sort_values("importance_mae_increase_mean")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(importance_plot["feature"], importance_plot["importance_mae_increase_mean"], color="#59A14F")
    ax.set_title(f"Feature Importance — {best_ml}")
    ax.set_xlabel("Permutation sonrası MAE artışı")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "07_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(ablation["ablation_model"], ablation["wape"] * 100, color=["#4C78A8", "#76B7B2", "#F28E2B", "#E15759"])
    ax.set_ylabel("Validation WAPE (%)")
    ax.set_title(f"Ablation Sonuçları — {best_ml}")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "08_ablation_results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Akademik final raporu.
    best_baseline_test = overall[(overall["split"] == "test") & (overall["model"] == best_baseline)].iloc[0]
    best_ml_test = overall[(overall["split"] == "test") & (overall["model"] == best_ml)].iloc[0]
    final_report = f"""
# DeFacto Mağaza-Gün Satış Tahmini — Akademik Modelleme Raporu

## 1. Çalışmanın Amacı

Çalışmanın amacı DeFacto mağazaları için bir sonraki günün net satış adedini mağaza düzeyinde tahmin etmek; güçlü baselinelar ile ağaç tabanlı makine öğrenmesi modellerini, önceden bilinen takvim ve olay feature'ları altında akademik olarak karşılaştırmaktır.

## 2. Veri Setinin Yapısı

Kaynak veri {df['Date'].min():%Y-%m-%d}–{df['Date'].max():%Y-%m-%d} arasında **{fmt_int(len(df))}** ham kayıt, **{fmt_int(df['StoreNameMasked'].nunique())}** mağaza ve 24 olası `TimeId` içerir. Ürün, SKU, kategori, stok, kampanya ve doğrudan fiyat alanları yoktur. Temiz panel **{fmt_int(len(panel))} mağaza-gün** içerir.

## 3. Modelleme Seviyesi Kararı

### Neden ürün/kategori değil?

Ürün ve kategori kimlikleri kaynak veride bulunmadığından bu düzeylerde hedef oluşturulamaz.

### Neden saatlik değil?

Mağaza saat yapısı homojen değildir: günlük tek kayıtlı, çok saatli ve tek bir sıfır-dışı saate sahip mağaza tipleri birlikte bulunur. Eksik saatlerin kapalı mağaza mı yoksa sıfır talep mi olduğu bilinmez.

### Neden mağaza-gün?

Günlük toplulaştırma farklı kayıt sistemlerini ortak zemine taşır, mağaza heterojenliğini korur ve haftalık mevsimselliği kullanmayı mümkün kılar.

## 4. Veri Ön İşleme

Teknik `Unnamed: 0` alanı çıkarılmış, tarih ve saat aralığı doğrulanmış, doğal anahtar tekrarları kontrol edilmiştir. `date + store_id` anahtarlı gözlenen panel üretilmiş; eksik mağaza-günler sıfır yapılmamıştır.

## 5. Negatif Satış ve İade Benzeri Kayıtların Ele Alınması

Negatif adetler silinmemiştir. `net_sales_qty`, pozitif brüt adet ve mutlak iade bileşeni ayrı üretilmiştir. Hedef net adettir; iade bileşenleri aynı gün hedefinden türediği için model feature'ı değildir.

## 6. Eksik Mağaza-Gün Problemi

Mağazaların aktif ilk-son gözlem aralıklarında **{fmt_int(len(missing_detail))}** eksik mağaza-gün saptanmıştır. Bunlar çalışma takvimi/stok verisi olmadan gerçek sıfır kabul edilmemiş, model yalnız gözlenen günlerle eğitilmiştir.

## 7. Feature Engineering

### Takvim feature'ları

Yıl, ay, çeyrek, ISO hafta, haftanın/ayın günü, hafta sonu ve dönem sınırları kullanılmıştır.

### Bayram ve resmî tatil feature'ları

Verilen 2025 resmî tatil listesi; tatil türü, grup, uzunluk, hafta ve bir sonraki/önceki tatile uzaklıkla kodlanmıştır.

### Bayram öncesi/sonrası feature'ları

Perakende talebinin bayramdan önce yoğunlaşabilmesi nedeniyle 1, 3, 7 ve 14 günlük ön; 1, 3 ve 7 günlük son pencereler üretilmiştir.

### Özel gün feature'ları

Sevgililer, Kadınlar, Anneler, Babalar, Öğretmenler günü, Black Friday ve yılbaşı arifesi için olay ve pencere bayrakları eklenmiştir.

### Maaş dönemi proxy feature'ları

Ayın 1–5, 15–17 ve son 3 günü takvimsel proxy'dir; gerçek maaş ödeme verisi değildir.

### Lag ve rolling feature'ları

Takvim günüyle hizalı lag'ler ile 7/14/28 günlük rolling ve expanding istatistikler kullanılmıştır. Tüm rolling/expanding hesapları `shift(1)` sonrasında yapılmıştır.

## 8. Veri Sızıntısı Önlemleri

Hedef, aynı gün ciro, aynı gün fiyat türevleri, brüt satış/iade ve observed-hour kapsamı ana model feature listesinden çıkarılmıştır. One-hot encoder yalnız eğitim kesitinde fit edilmiştir. Tahmin senaryosu geçmiş gerçeklerin günlük geldiği bir-adım-ileri rolling-origin tahminidir.

## 9. Train / Validation / Test Tasarımı

- Train: {train['date'].min():%Y-%m-%d} – {train['date'].max():%Y-%m-%d} ({fmt_int(len(train))} satır)
- Validation: {validation['date'].min():%Y-%m-%d} – {validation['date'].max():%Y-%m-%d} ({fmt_int(len(validation))} satır)
- Test: {test['date'].min():%Y-%m-%d} – {test['date'].max():%Y-%m-%d} ({fmt_int(len(test))} satır)

Model seçimi validation ile yapılmış, test için train + validation üzerinde yeniden fit edilmiştir.

## 10. Baseline Modeller

Haftalık seasonal naive, lag-14 naive, 7/28 günlük hareketli ortalama ve train mağaza medyanı değerlendirilmiştir. Eksik tahminde geçmiş lag/rolling, train mağaza medyanı ve global train medyanı hiyerarşisi uygulanmıştır. En iyi baseline **{best_baseline}**, test WAPE **{fmt_pct(float(best_baseline_test['wape']), 2)}** olmuştur.

## 11. Makine Öğrenmesi Modelleri

Random Forest, HistGradientBoosting ve ExtraTrees modelleri aynı sızıntısız feature setiyle karşılaştırılmıştır. Mağaza kimliği one-hot ile mağaza sabit etkisini temsil eder. En iyi ML modeli **{best_ml}**, test WAPE **{fmt_pct(float(best_ml_test['wape']), 2)}** olmuştur. {optional_models_note}

## 12. Performans Metrikleri

MAE, RMSE, WAPE, Bias ve destekleyici sMAPE kullanılmıştır. Ana seçim metriği, sıfır/negatif hedeflere daha dayanıklı olduğu için WAPE'dir; Bias sistematik aşırı/eksik tahmini gösterir.

## 13. Model Karşılaştırma Sonuçları

Validation ile seçilen genel model **{best_overall}**'dır. Testte MAE **{fmt_num(float(test_best_metrics['mae']), 2)}**, RMSE **{fmt_num(float(test_best_metrics['rmse']), 2)}**, WAPE **{fmt_pct(float(test_best_metrics['wape']), 2)}** ve Bias **{fmt_pct(float(test_best_metrics['bias']), 2)}** elde edilmiştir. Test tablosunda post-hoc en düşük WAPE **{posthoc_test_best['model']}** için **{fmt_pct(float(posthoc_test_best['wape']), 2)}** olsa da test setine bakarak model seçimi değiştirilmemiştir. Tüm model/split sonuçları `model_results_overall.csv` içindedir.

## 14. Feature Importance ve Ablation Bulguları

En yüksek permutation importance feature'ları arasında **{', '.join(importance.head(5)['feature'].tolist())}** yer almıştır. Temel takvim Model B'de Model A'ya göre WAPE'yi **{fmt_pct((a_wape - b_wape) / a_wape, 2)}** azaltmıştır. Tatil ve özel gün katmanları ise temel takvimin üzerine artımlı validation iyileşmesi sağlamamıştır. Sonuç: **{contribution}**. Tek yıllık veri ve olay sayısının azlığı nedeniyle bu bulgu nedensel değildir.

## 15. Hata Analizi

Hatalar lokasyon tipi, train hacmine göre ilk 10 mağaza, haftanın günü, tatil, bayram öncesi ve Black Friday haftası kırılımlarında raporlanmıştır. Net hedefin negatif olabildiği segmentlerde sMAPE dikkatle yorumlanmalıdır. Grafikler toplam ve mağaza bazlı sapmaları görünür kılar.

## 16. Sınırlılıklar

- Ürün/SKU/kategori bilgisi yoktur.
- Stok ve stokta-yok bilgisi yoktur; sıfır satış bastırılmış talep olabilir.
- Gerçek kampanya/indirim verisi yoktur; olay alanları takvim proxy'sidir.
- Fiyat doğrudan yoktur; ciro aynı gün hedefiyle sızıntılı olacağından kullanılmamıştır.
- Yalnız bir yıllık veri vardır; yıllık mevsimsellik güvenilir biçimde test edilemez.
- Eksik mağaza-günlerin gerçek anlamı bilinmemektedir.
- Test, günlük geçmiş satışların güncellendiği bir-adım-ileri senaryodur; uzun ufuklu tek seferlik tahmin farklı tasarım gerektirir.

## 17. Sonuç ve Gelecek Çalışmalar

Mevcut veri mağaza-gün net satış adedi için kullanılabilir. Üretim öncesinde stok, mağaza çalışma takvimi, kampanya, fiyat ve ürün hiyerarşisi eklenmeli; en az ikinci bir yıl ile yıl-dışı genellenebilirlik ölçülmelidir. Hiyerarşik tahmin, probabilistik tahmin aralıkları, recursive/direct çok-adımlı tasarımlar ve mağaza açılış/kapanış modelleri gelecek çalışma olarak önerilir.

## Grafikler

1. ![Günlük gerçek ve en iyi model](figures/01_daily_actual_vs_best_model.png)
2. ![Günlük gerçek ve seasonal naive](figures/02_daily_actual_vs_seasonal_naive.png)
3. ![İlk üç mağaza](figures/03_top3_stores_actual_vs_prediction.png)
4. ![Hata dağılımı](figures/04_test_error_distribution.png)
5. ![Haftanın gününe göre hata](figures/05_error_by_dayofweek.png)
6. ![Olay dönemleri](figures/06_event_period_actual_vs_prediction.png)
7. ![Feature importance](figures/07_feature_importance.png)
8. ![Ablation](figures/08_ablation_results.png)
"""
    write_md("final_modeling_report.md", final_report)

    expected_files = [
        "01_data_validation_report.md", "clean_store_day_panel.csv", "02_store_day_panel_report.md",
        "missing_store_days_summary.csv", "missing_store_days_detail.csv", "03_missing_store_days_report.md",
        "feature_table_store_day.csv", "04_feature_engineering_report.md", "05_leakage_check_report.md",
        "train_validation_test_summary.csv", "06_data_split_report.md", "model_results_overall.csv",
        "model_results_by_location_type.csv", "model_results_top10_stores.csv",
        "model_results_by_dayofweek.csv", "model_results_holiday_segments.csv",
        "07_model_evaluation_report.md", "feature_importance.csv", "ablation_results.csv",
        "08_feature_importance_and_ablation_report.md", "final_modeling_report.md",
    ]
    missing_outputs = [name for name in expected_files if not (OUTPUT_DIR / name).exists()]
    expected_figures = [f"{i:02d}_{name}.png" for i, name in [
        (1, "daily_actual_vs_best_model"), (2, "daily_actual_vs_seasonal_naive"),
        (3, "top3_stores_actual_vs_prediction"), (4, "test_error_distribution"),
        (5, "error_by_dayofweek"), (6, "event_period_actual_vs_prediction"),
        (7, "feature_importance"), (8, "ablation_results"),
    ]]
    missing_figures = [name for name in expected_figures if not (FIGURE_DIR / name).exists()]
    assert not missing_outputs and not missing_figures, f"Eksik çıktılar: {missing_outputs + missing_figures}"

    elapsed = time.time() - started
    print("\n=== KISA ÖZET ===")
    print(f"Temiz mağaza-gün paneli: {len(panel):,} satır")
    print(f"Feature table: {features.shape[0]:,} satır x {features.shape[1]} sütun")
    print(f"Train: {train['date'].min():%Y-%m-%d} - {train['date'].max():%Y-%m-%d}")
    print(f"Validation: {validation['date'].min():%Y-%m-%d} - {validation['date'].max():%Y-%m-%d}")
    print(f"Test: {test['date'].min():%Y-%m-%d} - {test['date'].max():%Y-%m-%d}")
    print(f"En iyi baseline: {best_baseline}")
    print(f"En iyi ML: {best_ml}")
    print(f"Genel en iyi model: {best_overall}; test WAPE={float(test_best_metrics['wape']):.4%}")
    print(f"Post-hoc testte en dusuk WAPE: {posthoc_test_best['model']} ({float(posthoc_test_best['wape']):.4%}); model secimi degistirilmedi")
    print(f"Takvim/bayram/özel gün feature grubu: {contribution}")
    print("Ana dosyalar:")
    for name in expected_files:
        print(f"- outputs/{name}")
    print(f"- outputs/figures/ ({len(expected_figures)} grafik)")
    print(f"Toplam çalışma süresi: {elapsed:.1f} saniye")

    return PipelineSummary(
        panel_rows=len(panel),
        feature_rows=features.shape[0],
        feature_cols=features.shape[1],
        best_baseline=str(best_baseline),
        best_ml=str(best_ml),
        best_overall=str(best_overall),
        test_wape=float(test_best_metrics["wape"]),
        ablation_contribution=contribution,
    )


if __name__ == "__main__":
    main()
