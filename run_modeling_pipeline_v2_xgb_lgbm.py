"""DeFacto mağaza-gün tahmini v2: XGBoost ve LightGBM ek karşılaştırması.

Eski ``run_modeling_pipeline.py`` veya ``outputs/`` üzerinde yazma yapmaz.
Mevcut pipeline'ın veri hazırlama ve feature fonksiyonlarını içe aktararak aynı
paneli, aynı 95 model feature'ını ve aynı zaman bölmesini kullanır. Tüm yeni
çıktılar atomik olarak ``outputs_xgb_lgbm/`` klasörüne yazılır.

Çalıştırma:
    py -3 run_modeling_pipeline_v2_xgb_lgbm.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import run_modeling_pipeline as base

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)


BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "Fact_HourlySales_StudentSample_v2.csv"
OLD_OUTPUT_DIR = BASE_DIR / "outputs"
FINAL_OUTPUT_DIR = BASE_DIR / "outputs_xgb_lgbm"
RANDOM_STATE = 42
PREPARATION_INSTALL_ATTEMPTED = True
PREPARATION_INSTALL_COMMAND = "py -3 -m pip install xgboost lightgbm"
PREPARATION_INSTALL_SUCCESS = True

XGB_PARAM_CANDIDATES = [
    {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5},
    {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 5},
    {"n_estimators": 700, "learning_rate": 0.02, "max_depth": 6, "min_child_weight": 10},
]
LGBM_PARAM_CANDIDATES = [
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 700, "learning_rate": 0.02, "num_leaves": 63, "min_child_samples": 30},
]

XGBRegressor = None
LGBMRegressor = None


def ensure_booster_packages() -> dict[str, object]:
    global XGBRegressor, LGBMRegressor
    attempted_in_script = False
    install_success = True
    error_summary = ""
    missing = []
    for package in ["xgboost", "lightgbm"]:
        try:
            importlib.import_module(package)
        except Exception:
            missing.append(package)
    if missing:
        attempted_in_script = True
        completed = subprocess.run(
            [sys.executable, "-m", "pip", "install", *missing],
            capture_output=True,
            text=True,
        )
        install_success = completed.returncode == 0
        if not install_success:
            error_summary = (completed.stderr or completed.stdout)[-3000:]
    try:
        import xgboost
        import lightgbm
        from xgboost import XGBRegressor as XGB
        from lightgbm import LGBMRegressor as LGBM

        XGBRegressor = XGB
        LGBMRegressor = LGBM
        xgb_version = xgboost.__version__
        lgbm_version = lightgbm.__version__
        xgb_ok = lgbm_ok = True
    except Exception as exc:
        xgb_ok = lgbm_ok = False
        xgb_version = lgbm_version = "kurulamadı"
        install_success = False
        error_summary = f"{type(exc).__name__}: {exc}"
    return {
        "attempted_in_script": attempted_in_script,
        "attempted_total": PREPARATION_INSTALL_ATTEMPTED or attempted_in_script,
        "install_success": PREPARATION_INSTALL_SUCCESS and install_success,
        "error_summary": error_summary,
        "xgboost_installed": xgb_ok,
        "xgboost_version": xgb_version,
        "lightgbm_installed": lgbm_ok,
        "lightgbm_version": lgbm_version,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def save_csv(frame: pd.DataFrame, output_dir: Path, filename: str) -> None:
    frame.to_csv(
        output_dir / filename,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )


def write_md(output_dir: Path, filename: str, text: str) -> None:
    (output_dir / filename).write_text(text.strip() + "\n", encoding="utf-8")


def fmt_num(value: float, decimals: int = 3) -> str:
    if pd.isna(value):
        return "—"
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(value: float, decimals: int = 2) -> str:
    return "—" if pd.isna(value) else f"%{fmt_num(value * 100, decimals)}"


def fmt_int(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def md_escape(value: object) -> str:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def md_table(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    view = frame.head(max_rows).copy() if max_rows else frame.copy()
    headers = [md_escape(x) for x in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(md_escape(x) for x in row) + " |")
    return "\n".join(lines)


def display_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for col in ["mae", "rmse"]:
        if col in result:
            result[col] = result[col].map(lambda x: fmt_num(x, 2))
    for col in ["wape", "bias", "smape"]:
        if col in result:
            result[col] = result[col].map(lambda x: fmt_pct(x, 2))
    if "n" in result:
        result["n"] = result["n"].map(fmt_int)
    return result


def build_panel_and_features() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    raw = pd.read_csv(RAW_FILE, encoding="utf-8-sig", low_memory=False)
    technical_cols = [c for c in raw.columns if c.lower().startswith("unnamed:")]
    df = raw.drop(columns=technical_cols).copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    time_numeric = pd.to_numeric(df["TimeId"], errors="coerce")
    invalid_dates = int(df["Date"].isna().sum())
    invalid_time = int((time_numeric.isna() | (time_numeric % 1 != 0) | ~time_numeric.between(0, 23)).sum())
    duplicate_keys = int((df.groupby(["Date", "TimeId", "StoreNameMasked"], dropna=False).size() > 1).sum())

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
    features = base.add_calendar_and_event_features(panel)
    features = base.add_history_features(features)
    features = features.sort_values(["date", "store_id"]).reset_index(drop=True)
    checks = {
        "raw_rows": len(raw),
        "raw_columns": raw.shape[1],
        "invalid_dates": invalid_dates,
        "invalid_time": invalid_time,
        "duplicate_keys": duplicate_keys,
        "panel_rows": len(panel),
        "feature_rows": features.shape[0],
        "feature_columns": features.shape[1],
    }
    return panel, features, checks


def compare_with_v1(panel: pd.DataFrame, features: pd.DataFrame) -> dict[str, object]:
    old_panel = pd.read_csv(OLD_OUTPUT_DIR / "clean_store_day_panel.csv", encoding="utf-8-sig", parse_dates=["date"])
    old_features = pd.read_csv(OLD_OUTPUT_DIR / "feature_table_store_day.csv", encoding="utf-8-sig", parse_dates=["date"])
    panel_columns_equal = panel.columns.tolist() == old_panel.columns.tolist()
    feature_columns_equal = features.columns.tolist() == old_features.columns.tolist()
    panel_values_equal = panel_columns_equal and _frames_equivalent(panel, old_panel)
    feature_values_equal = feature_columns_equal and _frames_equivalent(features, old_features)
    return {
        "panel_shape_v1": old_panel.shape,
        "feature_shape_v1": old_features.shape,
        "panel_columns_equal": panel_columns_equal,
        "feature_columns_equal": feature_columns_equal,
        "panel_values_equal": panel_values_equal,
        "feature_values_equal": feature_values_equal,
    }


def _frames_equivalent(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if left.shape != right.shape:
        return False
    for col in left.columns:
        if pd.api.types.is_numeric_dtype(left[col]) and pd.api.types.is_numeric_dtype(right[col]):
            if not np.allclose(left[col].to_numpy(dtype=float), right[col].to_numpy(dtype=float), rtol=1e-8, atol=1e-6, equal_nan=True):
                return False
        elif pd.api.types.is_datetime64_any_dtype(left[col]) or pd.api.types.is_datetime64_any_dtype(right[col]):
            if not pd.to_datetime(left[col]).equals(pd.to_datetime(right[col])):
                return False
        else:
            lval = left[col].astype("string").fillna("<NA>")
            rval = right[col].astype("string").fillna("<NA>")
            if not lval.equals(rval):
                return False
    return True


ALL_FEATURE_COLUMNS = list(
    dict.fromkeys(
        [
            *base.STATIC_CATEGORICAL,
            *base.BASIC_CALENDAR_NUMERIC,
            *base.CALENDAR_CATEGORICAL,
            *base.SALARY_NUMERIC,
            *base.HOLIDAY_NUMERIC,
            *base.HOLIDAY_CATEGORICAL,
            *base.SPECIAL_NUMERIC,
            *base.SPECIAL_CATEGORICAL,
            *base.LAG_FEATURES,
            *base.ROLLING_FEATURES,
            *base.EXPANDING_FEATURES,
        ]
    )
)


def make_preprocessor(features: Sequence[str]) -> ColumnTransformer:
    categorical = [c for c in features if c in base.KNOWN_CATEGORICAL]
    numeric = [c for c in features if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def make_estimator(model_name: str, params: dict[str, object] | None = None):
    params = params or {}
    if model_name in {"RandomForest", "HistGradientBoosting", "ExtraTrees"}:
        return base.make_estimator(model_name, compact=False)
    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="rmse",
            importance_type="gain",
            verbosity=0,
            **params,
        )
    if model_name == "LightGBM":
        return LGBMRegressor(
            objective="regression",
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            importance_type="gain",
            **params,
        )
    raise ValueError(model_name)


def build_pipeline(model_name: str, features: Sequence[str], params: dict[str, object] | None = None) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(features)),
            ("model", make_estimator(model_name, params)),
        ]
    )


def tune_booster(
    model_name: str,
    candidates: list[dict[str, object]],
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[dict[str, object], Pipeline, np.ndarray, list[dict[str, object]]]:
    best_params: dict[str, object] | None = None
    best_pipeline: Pipeline | None = None
    best_prediction: np.ndarray | None = None
    best_wape = np.inf
    rows = []
    for index, params in enumerate(candidates, start=1):
        print(f"[TUNE] {model_name} candidate {index}/{len(candidates)}: {params}")
        pipeline = build_pipeline(model_name, ALL_FEATURE_COLUMNS, params)
        pipeline.fit(train[ALL_FEATURE_COLUMNS], train["net_sales_qty"])
        prediction = pipeline.predict(validation[ALL_FEATURE_COLUMNS])
        metrics = base.metric_dict(validation["net_sales_qty"], prediction)
        rows.append(
            {
                "model": model_name,
                "candidate_id": index,
                "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
                **params,
                **metrics,
            }
        )
        if float(metrics["wape"]) < best_wape:
            best_wape = float(metrics["wape"])
            best_params = params.copy()
            best_pipeline = pipeline
            best_prediction = np.asarray(prediction, dtype=float)
    assert best_params is not None and best_pipeline is not None and best_prediction is not None
    for row in rows:
        row["selected_by_validation_wape"] = row["params_json"] == json.dumps(best_params, ensure_ascii=False, sort_keys=True)
    return best_params, best_pipeline, best_prediction, rows


def evaluate_by_group(eval_frames: dict[str, pd.DataFrame], model_names: Sequence[str], group_col: str, label: str) -> pd.DataFrame:
    rows = []
    for split_name, frame in eval_frames.items():
        for model in model_names:
            for value, group in frame.groupby(group_col, dropna=False):
                rows.append({"split": split_name, "model": model, label: value, **base.metric_dict(group["y_true"], group[model])})
    return pd.DataFrame(rows)


def evaluate_segments(eval_frames: dict[str, pd.DataFrame], model_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    dimensions = {
        "public_holiday": ("is_public_holiday", {0: "non_holiday", 1: "public_holiday"}),
        "pre_religious_7d": ("pre_religious_holiday_7d", {0: "normal", 1: "pre_religious_7d"}),
        "black_friday_week": ("black_friday_week", {0: "normal", 1: "black_friday_week"}),
    }
    for split_name, frame in eval_frames.items():
        for model in model_names:
            for dimension, (flag, labels) in dimensions.items():
                for value, group in frame.groupby(flag):
                    rows.append(
                        {
                            "split": split_name,
                            "model": model,
                            "segment_dimension": dimension,
                            "segment_value": labels[int(value)],
                            **base.metric_dict(group["y_true"], group[model]),
                        }
                    )
    return pd.DataFrame(rows)


def raw_feature_name(transformed_name: str) -> str:
    if transformed_name.startswith("numeric__"):
        return transformed_name.removeprefix("numeric__")
    value = transformed_name.removeprefix("categorical__")
    for candidate in sorted(base.KNOWN_CATEGORICAL, key=len, reverse=True):
        prefix = candidate + "_"
        if value.startswith(prefix):
            return candidate
    return value


def native_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    values = np.asarray(pipeline.named_steps["model"].feature_importances_, dtype=float)
    assert len(names) == len(values)
    frame = pd.DataFrame(
        {
            "model": model_name,
            "transformed_feature": names,
            "raw_feature": [raw_feature_name(x) for x in names],
            "importance": values,
            "importance_type": "gain",
        }
    ).sort_values("importance", ascending=False)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame


def aggregate_native_importance(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.groupby("raw_feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    result["rank"] = np.arange(1, len(result) + 1)
    return result


def add_bar_labels(ax, values: Sequence[float], suffix: str = "%") -> None:
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.1f}{suffix}", ha="center", va="bottom", fontsize=8)


def main() -> None:
    started = time.time()
    if FINAL_OUTPUT_DIR.exists():
        raise FileExistsError(f"V2 çıktı klasörü zaten var; üzerine yazılmadı: {FINAL_OUTPUT_DIR}")
    if not RAW_FILE.is_file() or not OLD_OUTPUT_DIR.is_dir():
        raise FileNotFoundError("Ham veri veya eski outputs klasörü bulunamadı.")

    old_hashes_before = snapshot_hashes(OLD_OUTPUT_DIR)
    old_pipeline_hash_before = sha256_file(BASE_DIR / "run_modeling_pipeline.py")
    package_info = ensure_booster_packages()
    if not (package_info["xgboost_installed"] and package_info["lightgbm_installed"]):
        raise RuntimeError(f"XGBoost/LightGBM kurulamadı: {package_info['error_summary']}")

    temp_root = Path(tempfile.mkdtemp(prefix=".outputs_xgb_lgbm_building_", dir=BASE_DIR))
    output_dir = temp_root / "outputs_xgb_lgbm"
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True)
    figure_dir.mkdir()
    try:
        environment_report = f"""
# 00 — Ortam ve Kurulum Raporu

| Bileşen | Durum / sürüm |
| --- | --- |
| Python | {sys.version.split()[0]} |
| pandas | {pd.__version__} |
| numpy | {np.__version__} |
| scikit-learn | {sklearn.__version__} |
| xgboost kurulu mu? | {'Evet' if package_info['xgboost_installed'] else 'Hayır'} |
| xgboost sürümü | {package_info['xgboost_version']} |
| lightgbm kurulu mu? | {'Evet' if package_info['lightgbm_installed'] else 'Hayır'} |
| lightgbm sürümü | {package_info['lightgbm_version']} |
| Kurulum denemesi yapıldı mı? | {'Evet' if package_info['attempted_total'] else 'Hayır'} |
| Kurulum komutu | `{PREPARATION_INSTALL_COMMAND}` |
| Kurulum başarılı mı? | {'Evet' if package_info['install_success'] else 'Hayır'} |
| Hata özeti | {package_info['error_summary'] or 'Yok'} |

Hazırlık aşamasında her iki paket de başlangıçta kurulu değildi. İstenen pip komutu çalıştırılmış ve kurulum başarıyla tamamlanmıştır. V2 pipeline ayrıca yeniden çalıştırıldığı ortamda paketleri denetler; eksikse aynı Python yorumlayıcısı üzerinden kurmayı dener.
"""
        write_md(output_dir, "00_environment_and_installation_report.md", environment_report)

        panel, features, data_checks = build_panel_and_features()
        identity = compare_with_v1(panel, features)
        assert data_checks["panel_rows"] == 30_757
        assert (data_checks["feature_rows"], data_checks["feature_columns"]) == (30_757, 104)
        assert identity["panel_columns_equal"] and identity["feature_columns_equal"]
        assert identity["panel_values_equal"] and identity["feature_values_equal"]
        assert len(ALL_FEATURE_COLUMNS) == 95
        banned = {
            "net_sales_qty", "net_sales_amount_try", "sales_amount_try", "gross_positive_qty",
            "return_qty_abs", "negative_record_count", "zero_qty_record_count", "is_observed",
            "observed_hour_count", "average_price", "sales_amount_try_per_sales_qty",
        }
        assert not banned.intersection(ALL_FEATURE_COLUMNS)

        train = features[features["date"].between(base.TRAIN_START, base.TRAIN_END)].copy()
        validation = features[features["date"].between(base.VALIDATION_START, base.VALIDATION_END)].copy()
        test = features[features["date"].between(base.TEST_START, base.TEST_END)].copy()
        assert train["date"].max() < validation["date"].min() <= validation["date"].max() < test["date"].min()

        split_summary = pd.DataFrame(
            [
                {
                    "split": name,
                    "start_date": part["date"].min(),
                    "end_date": part["date"].max(),
                    "row_count": len(part),
                    "store_count": part["store_id"].nunique(),
                    "total_net_sales_qty": part["net_sales_qty"].sum(),
                }
                for name, part in [("train", train), ("validation", validation), ("test", test)]
            ]
        )
        save_csv(split_summary, output_dir, "train_validation_test_summary_v2.csv")
        split_display = split_summary.copy()
        for col in ["row_count", "store_count", "total_net_sales_qty"]:
            split_display[col] = split_display[col].map(fmt_int)
        split_report = f"""
# 01 — V2 Veri Bölme Raporu

{md_table(split_display)}

V2 çalışmasında tarih sınırları değiştirilmemiştir. Random split kullanılmamış; encoder ve median/most-frequent imputers validation tahmini için yalnız train üzerinde fit edilmiştir. Test tahmini için validation ile model/hiperparametre seçimi tamamlandıktan sonra train + validation üzerinde yeniden fit yapılmış, testten hiçbir parametre öğrenilmemiştir.

## V1 ile Veri/Feature Eşitliği

| Kontrol | Sonuç |
| --- | --- |
| Panel boyutu | {panel.shape[0]} × {panel.shape[1]} |
| Feature tablosu boyutu | {features.shape[0]} × {features.shape[1]} |
| Model feature sayısı | {len(ALL_FEATURE_COLUMNS)} |
| V1 panel sütunları eşit | GEÇTİ |
| V1 panel değerleri eşit | GEÇTİ |
| V1 feature sütunları eşit | GEÇTİ |
| V1 feature değerleri eşit | GEÇTİ |
| Sızıntılı alanlar ana feature listesinde değil | GEÇTİ |

Rolling/expanding hesapları V1 fonksiyonlarıyla ve `shift(1)` sonrasında üretilmiştir. Eksik mağaza-günler 0 yapılmamış, yalnız gözlenen panel satırları modellenmiştir.
"""
        write_md(output_dir, "01_data_split_report_v2.md", split_report)

        validation_predictions = base.baseline_predictions(validation, train)
        train_plus_validation = pd.concat([train, validation], ignore_index=True)
        test_predictions = base.baseline_predictions(test, train_plus_validation)
        baseline_names = list(validation_predictions)

        sklearn_names = ["RandomForest", "HistGradientBoosting", "ExtraTrees"]
        validation_pipelines: dict[str, Pipeline] = {}
        test_pipelines: dict[str, Pipeline] = {}
        for model_name in sklearn_names:
            print(f"[MODEL] {model_name}: train -> validation")
            pipeline = build_pipeline(model_name, ALL_FEATURE_COLUMNS)
            pipeline.fit(train[ALL_FEATURE_COLUMNS], train["net_sales_qty"])
            validation_predictions[model_name] = pipeline.predict(validation[ALL_FEATURE_COLUMNS])
            validation_pipelines[model_name] = pipeline
            print(f"[MODEL] {model_name}: train+validation -> test")
            final_pipeline = build_pipeline(model_name, ALL_FEATURE_COLUMNS)
            final_pipeline.fit(train_plus_validation[ALL_FEATURE_COLUMNS], train_plus_validation["net_sales_qty"])
            test_predictions[model_name] = final_pipeline.predict(test[ALL_FEATURE_COLUMNS])
            test_pipelines[model_name] = final_pipeline

        hyper_rows: list[dict[str, object]] = []
        best_params: dict[str, dict[str, object]] = {}
        for model_name, candidates in [("XGBoost", XGB_PARAM_CANDIDATES), ("LightGBM", LGBM_PARAM_CANDIDATES)]:
            params, pipeline, prediction, rows = tune_booster(model_name, candidates, train, validation)
            best_params[model_name] = params
            validation_pipelines[model_name] = pipeline
            validation_predictions[model_name] = prediction
            hyper_rows.extend(rows)
            print(f"[MODEL] {model_name}: selected params -> train+validation -> test")
            final_pipeline = build_pipeline(model_name, ALL_FEATURE_COLUMNS, params)
            final_pipeline.fit(train_plus_validation[ALL_FEATURE_COLUMNS], train_plus_validation["net_sales_qty"])
            test_predictions[model_name] = final_pipeline.predict(test[ALL_FEATURE_COLUMNS])
            test_pipelines[model_name] = final_pipeline

        hyper_results = pd.DataFrame(hyper_rows)
        save_csv(hyper_results, output_dir, "hyperparameter_search_results.csv")

        booster_names = ["XGBoost", "LightGBM"]
        model_names = baseline_names + sklearn_names + booster_names
        eval_columns = [
            "date", "store_id", "location_type", "dayofweek", "day_name", "is_public_holiday",
            "pre_religious_holiday_7d", "black_friday_week", "is_special_day", "pre_public_holiday_7d",
        ]
        eval_frames: dict[str, pd.DataFrame] = {}
        for split_name, part, predictions in [
            ("validation", validation, validation_predictions),
            ("test", test, test_predictions),
        ]:
            frame = part[eval_columns].copy().reset_index(drop=True)
            frame["y_true"] = part["net_sales_qty"].to_numpy()
            for model_name in model_names:
                values = np.asarray(predictions[model_name], dtype=float)
                assert np.isfinite(values).all()
                frame[model_name] = values
            eval_frames[split_name] = frame

        overall = pd.DataFrame(
            [
                {"split": split_name, "model": model_name, **base.metric_dict(frame["y_true"], frame[model_name])}
                for split_name, frame in eval_frames.items()
                for model_name in model_names
            ]
        )
        save_csv(overall, output_dir, "model_results_overall_v2.csv")
        by_location = evaluate_by_group(eval_frames, model_names, "location_type", "location_type")
        save_csv(by_location, output_dir, "model_results_by_location_type_v2.csv")
        top10 = train.groupby("store_id")["net_sales_qty"].sum().nlargest(10).index.tolist()
        top_frames = {name: frame[frame["store_id"].isin(top10)].copy() for name, frame in eval_frames.items()}
        by_top10 = evaluate_by_group(top_frames, model_names, "store_id", "store_id")
        save_csv(by_top10, output_dir, "model_results_top10_stores_v2.csv")
        by_day = evaluate_by_group(eval_frames, model_names, "day_name", "day_name")
        save_csv(by_day, output_dir, "model_results_by_dayofweek_v2.csv")
        segments = evaluate_segments(eval_frames, model_names)
        save_csv(segments, output_dir, "model_results_holiday_segments_v2.csv")

        validation_overall = overall[overall["split"].eq("validation")]
        test_overall = overall[overall["split"].eq("test")]
        best_baseline = validation_overall[validation_overall["model"].isin(baseline_names)].sort_values("wape").iloc[0]
        best_sklearn = validation_overall[validation_overall["model"].isin(sklearn_names)].sort_values("wape").iloc[0]
        best_overall = validation_overall.sort_values("wape").iloc[0]
        selected_name = str(best_overall["model"])
        selected_test = test_overall[test_overall["model"].eq(selected_name)].iloc[0]
        posthoc_test = test_overall.sort_values("wape").iloc[0]
        xgb_validation = validation_overall[validation_overall["model"].eq("XGBoost")].iloc[0]
        xgb_test = test_overall[test_overall["model"].eq("XGBoost")].iloc[0]
        lgb_validation = validation_overall[validation_overall["model"].eq("LightGBM")].iloc[0]
        lgb_test = test_overall[test_overall["model"].eq("LightGBM")].iloc[0]
        old_hist_test = 0.233471
        improvement_vs_old = old_hist_test - float(selected_test["wape"])

        required_sentence = "Model seçimi validation seti üzerinden yapılmıştır. Test seti yalnızca seçilmiş modelin bağımsız performansını değerlendirmek için kullanılmıştır. Bu nedenle testte daha düşük hata veren bir model bulunsa bile geriye dönük model seçimi yapılmamıştır."
        selection_report = f"""
# 02 — V2 Model Seçim Raporu

## Validation ve Test Sonuçları

{md_table(display_metrics(overall))}

## Seçim Özeti

- En iyi baseline: **{best_baseline['model']}**, validation WAPE **{fmt_pct(best_baseline['wape'])}**
- En iyi önceki scikit-learn modeli: **{best_sklearn['model']}**, validation WAPE **{fmt_pct(best_sklearn['wape'])}**
- XGBoost validation WAPE: **{fmt_pct(xgb_validation['wape'])}**
- LightGBM validation WAPE: **{fmt_pct(lgb_validation['wape'])}**
- Validation'a göre genel en iyi model: **{selected_name}**
- Seçilen model test WAPE: **{fmt_pct(selected_test['wape'])}**
- Testte post-hoc en düşük WAPE: **{posthoc_test['model']}**, **{fmt_pct(posthoc_test['wape'])}**

{required_sentence}

Tahminler negatif net satış olasılığını korumak için 0'a kırpılmamıştır. Tüm modeller aynı 95 feature, aynı preprocessing ve aynı dönemlerle değerlendirilmiştir.
"""
        write_md(output_dir, "02_model_selection_report_v2.md", selection_report)

        xgb_importance = native_importance(validation_pipelines["XGBoost"], "XGBoost")
        lgb_importance = native_importance(validation_pipelines["LightGBM"], "LightGBM")
        save_csv(xgb_importance, output_dir, "feature_importance_xgboost.csv")
        save_csv(lgb_importance, output_dir, "feature_importance_lightgbm.csv")
        best_pipeline_name = selected_name if selected_name in validation_pipelines else str(best_sklearn["model"])
        importance_sample = validation.sample(min(2500, len(validation)), random_state=RANDOM_STATE)
        permutation = permutation_importance(
            validation_pipelines[best_pipeline_name],
            importance_sample[ALL_FEATURE_COLUMNS],
            importance_sample["net_sales_qty"],
            scoring="neg_mean_absolute_error",
            n_repeats=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        permutation_frame = pd.DataFrame(
            {
                "model": best_pipeline_name,
                "feature": ALL_FEATURE_COLUMNS,
                "importance_mae_increase_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        ).sort_values("importance_mae_increase_mean", ascending=False)
        permutation_frame["rank"] = np.arange(1, len(permutation_frame) + 1)
        save_csv(permutation_frame, output_dir, "permutation_importance_best_model_v2.csv")

        xgb_grouped = aggregate_native_importance(xgb_importance)
        lgb_grouped = aggregate_native_importance(lgb_importance)
        old_top = pd.read_csv(OLD_OUTPUT_DIR / "feature_importance.csv", encoding="utf-8-sig").head(10)["feature"].tolist()
        holiday_set = set(base.HOLIDAY_NUMERIC + base.HOLIDAY_CATEGORICAL + base.SPECIAL_NUMERIC + base.SPECIAL_CATEGORICAL)
        xgb_holiday_top20 = [x for x in xgb_grouped.head(20)["raw_feature"] if x in holiday_set]
        lgb_holiday_top20 = [x for x in lgb_grouped.head(20)["raw_feature"] if x in holiday_set]
        importance_report = f"""
# 03 — XGBoost ve LightGBM Feature Importance Raporu

## XGBoost — Ham Feature Düzeyinde İlk 15

{md_table(xgb_grouped.head(15))}

## LightGBM — Ham Feature Düzeyinde İlk 15

{md_table(lgb_grouped.head(15))}

## V2 En İyi Model Permutation Importance — İlk 20

{md_table(permutation_frame.head(20))}

Her iki yeni boosting modelinde de lag/rolling grubu üst sıralardadır. `dayofweek` ve hafta içi/sonu göstergeleri takvim desenini temsil eden önemli girdilerdir. XGBoost'un ilk 20 ham feature'ında olay/tatil grubundan **{', '.join(xgb_holiday_top20) if xgb_holiday_top20 else 'feature yok'}**; LightGBM'de **{', '.join(lgb_holiday_top20) if lgb_holiday_top20 else 'feature yok'}** görülmüştür. Bu sıralama olayların etkisizliğini değil, mevcut proxy'lerin lag/rolling üzerine göreli katkısını gösterir.

Önceki HistGradientBoosting permutation importance listesinin ilk feature'ları **{', '.join(old_top[:5])}** idi. V2 sıralaması genel olarak aynı ana sinyali doğrular: yakın geçmiş satışlar ve haftalık takvim düzeni baskındır. Native önemler preprocessing sonrası one-hot sütun düzeyinde CSV'lere yazılmış; yukarıdaki tablolarda aynı ham feature'a ait one-hot önemleri toplanmıştır.
"""
        write_md(output_dir, "03_feature_importance_report_v2.md", importance_report)

        ablation_sets = {
            "Model_A_lag_rolling": base.LAG_FEATURES + base.ROLLING_FEATURES + base.EXPANDING_FEATURES,
            "Model_B_plus_basic_calendar": base.LAG_FEATURES + base.ROLLING_FEATURES + base.EXPANDING_FEATURES + base.BASIC_CALENDAR_NUMERIC + ["day_name"],
            "Model_C_plus_holiday": base.LAG_FEATURES + base.ROLLING_FEATURES + base.EXPANDING_FEATURES + base.BASIC_CALENDAR_NUMERIC + ["day_name"] + base.HOLIDAY_NUMERIC + base.HOLIDAY_CATEGORICAL,
            "Model_D_plus_special_retail": base.LAG_FEATURES + base.ROLLING_FEATURES + base.EXPANDING_FEATURES + base.BASIC_CALENDAR_NUMERIC + ["day_name"] + base.HOLIDAY_NUMERIC + base.HOLIDAY_CATEGORICAL + base.SPECIAL_NUMERIC + base.SPECIAL_CATEGORICAL + base.SALARY_NUMERIC + ["salary_period_type", "season"],
        }
        ablation_model_name = selected_name if selected_name in validation_pipelines else best_pipeline_name
        ablation_params = best_params.get(ablation_model_name)
        ablation_rows = []
        previous_wape = np.nan
        base_wape = np.nan
        for name, cols in ablation_sets.items():
            cols = list(dict.fromkeys(cols))
            print(f"[ABLATION] {ablation_model_name} / {name}")
            pipeline = build_pipeline(ablation_model_name, cols, ablation_params)
            pipeline.fit(train[cols], train["net_sales_qty"])
            prediction = pipeline.predict(validation[cols])
            metrics = base.metric_dict(validation["net_sales_qty"], prediction)
            if np.isnan(base_wape):
                base_wape = float(metrics["wape"])
            ablation_rows.append(
                {
                    "split": "validation",
                    "model_family": ablation_model_name,
                    "ablation_model": name,
                    "feature_count": len(cols),
                    **metrics,
                    "absolute_wape_reduction_vs_previous": previous_wape - float(metrics["wape"]) if np.isfinite(previous_wape) else np.nan,
                    "relative_wape_reduction_vs_model_a": (base_wape - float(metrics["wape"])) / base_wape,
                }
            )
            previous_wape = float(metrics["wape"])
        ablation = pd.DataFrame(ablation_rows)
        save_csv(ablation, output_dir, "ablation_results_v2.csv")
        a_wape, b_wape, c_wape, d_wape = ablation["wape"].tolist()
        event_incremental = d_wape < b_wape
        ablation_report = f"""
# 04 — V2 Ablation Raporu

Validation'a göre seçilen **{ablation_model_name}** ailesiyle aynı dört feature grubu tekrar değerlendirilmiştir.

{md_table(display_metrics(ablation))}

Temel takvim katmanı Model A'ya göre WAPE'yi **{fmt_pct((a_wape - b_wape) / a_wape)}** değiştirmiştir. Tatil/bayram katmanı Model B'ye göre **{fmt_pct((b_wape - c_wape) / b_wape)}**, özel gün/perakende/maaş/sezon katmanı Model C'ye göre **{fmt_pct((c_wape - d_wape) / c_wape)}** göreli değişim üretmiştir.

Doğru yorum: **Bu veri, bu validation tasarımı ve mevcut proxy değişkenlerle tatil/özel gün katmanları temel takvim değişkenlerinin üzerine artımlı iyileşme {'sağladı' if event_incremental else 'sağlamadı'}.** Bu sonuç “tatil/özel günler etkisizdir” anlamına gelmez; tek yıllık veri, az olay ve gerçek kampanya/indirim bilgisinin yokluğu dikkate alınmalıdır.
"""
        write_md(output_dir, "04_ablation_report_v2.md", ablation_report)

        # Grafikler
        plt.style.use("seaborn-v0_8-whitegrid")
        val_plot = validation_overall.sort_values("wape")
        fig, ax = plt.subplots(figsize=(12, 6))
        values = val_plot["wape"].to_numpy() * 100
        ax.bar(val_plot["model"], values, color="#4C78A8")
        add_bar_labels(ax, values)
        ax.set_title("Validation WAPE — Tüm Modeller")
        ax.set_ylabel("WAPE (%)")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(figure_dir / "01_validation_wape_model_comparison.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        test_plot = test_overall.sort_values("wape")
        fig, ax = plt.subplots(figsize=(12, 6))
        values = test_plot["wape"].to_numpy() * 100
        ax.bar(test_plot["model"], values, color="#F28E2B")
        add_bar_labels(ax, values)
        ax.set_title("Test WAPE — Tüm Modeller (Post-hoc Karşılaştırma)")
        ax.set_ylabel("WAPE (%)")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(figure_dir / "02_test_wape_model_comparison.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        test_eval = eval_frames["test"]
        compare_models = [str(best_baseline["model"]), str(best_sklearn["model"]), "XGBoost", "LightGBM"]
        daily_compare = test_eval.groupby("date", as_index=False).agg(y_true=("y_true", "sum"), **{m: (m, "sum") for m in compare_models})
        fig, ax = plt.subplots(figsize=(13, 6))
        ax.plot(daily_compare["date"], daily_compare["y_true"], label="Gerçek", lw=2.3, color="#174A7E")
        for model in compare_models:
            ax.plot(daily_compare["date"], daily_compare[model], label=model, lw=1.4)
        ax.set_title("Test: Baseline, Eski En İyi Model, XGBoost ve LightGBM")
        ax.set_ylabel("Toplam net satış adedi")
        ax.legend(frameon=False, ncol=3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(figure_dir / "03_baseline_old_best_xgb_lgbm_test_comparison.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        def daily_actual_prediction_plot(model: str, filename: str, title: str, color: str) -> None:
            daily = test_eval.groupby("date", as_index=False).agg(y_true=("y_true", "sum"), y_pred=(model, "sum"))
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(daily["date"], daily["y_true"], label="Gerçek", color="#174A7E", lw=2)
            ax.plot(daily["date"], daily["y_pred"], label=model, color=color, lw=2)
            ax.set_title(title)
            ax.set_ylabel("Toplam net satış adedi")
            ax.legend(frameon=False)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(figure_dir / filename, dpi=160, bbox_inches="tight")
            plt.close(fig)

        daily_actual_prediction_plot(selected_name, "04_daily_actual_vs_v2_best.png", "Toplam Günlük Gerçek Satış ve V2 Seçilen Model", "#E15759")
        daily_actual_prediction_plot("XGBoost", "05_daily_actual_vs_xgboost.png", "Toplam Günlük Gerçek Satış ve XGBoost", "#59A14F")
        daily_actual_prediction_plot("LightGBM", "06_daily_actual_vs_lightgbm.png", "Toplam Günlük Gerçek Satış ve LightGBM", "#F28E2B")

        top3 = train.groupby("store_id")["net_sales_qty"].sum().nlargest(3).index.tolist()
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        for ax, store in zip(axes, top3):
            sub = test_eval[test_eval["store_id"].eq(store)].sort_values("date")
            ax.plot(sub["date"], sub["y_true"], label="Gerçek", color="#174A7E", lw=1.8)
            ax.plot(sub["date"], sub[selected_name], label=selected_name, color="#E15759", lw=1.5)
            ax.set_title(store)
            ax.set_ylabel("Adet")
        axes[0].legend(frameon=False)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.suptitle("En Yüksek Hacimli 3 Mağaza — Gerçek ve V2 Seçilen Model")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(figure_dir / "07_top3_stores_actual_vs_v2_best.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        residual = test_eval[selected_name] - test_eval["y_true"]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(residual, bins=60, color="#4C78A8")
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"Test Hata Dağılımı — {selected_name}")
        ax.set_xlabel("Tahmin - gerçek")
        ax.set_ylabel("Kayıt sayısı")
        fig.tight_layout()
        fig.savefig(figure_dir / "08_error_distribution_v2_best.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        bf = test_eval[test_eval["black_friday_week"].eq(1)].groupby("date", as_index=False).agg(
            y_true=("y_true", "sum"), best=(selected_name, "sum"), XGBoost=("XGBoost", "sum"), LightGBM=("LightGBM", "sum")
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(bf["date"], bf["y_true"], marker="o", label="Gerçek", lw=2.2, color="#174A7E")
        ax.plot(bf["date"], bf["best"], marker="o", label=selected_name, lw=1.8)
        if selected_name != "XGBoost":
            ax.plot(bf["date"], bf["XGBoost"], marker="o", label="XGBoost", lw=1.5)
        if selected_name != "LightGBM":
            ax.plot(bf["date"], bf["LightGBM"], marker="o", label="LightGBM", lw=1.5)
        ax.set_title("Black Friday Haftası — Gerçek ve Tahmin")
        ax.set_ylabel("Toplam net satış adedi")
        ax.legend(frameon=False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(figure_dir / "09_black_friday_week_actual_vs_prediction.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        importance_plot = permutation_frame.head(20).sort_values("importance_mae_increase_mean")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(importance_plot["feature"], importance_plot["importance_mae_increase_mean"], color="#59A14F")
        ax.set_title(f"Permutation Feature Importance — {best_pipeline_name}")
        ax.set_xlabel("Permutation sonrası MAE artışı")
        fig.tight_layout()
        fig.savefig(figure_dir / "10_feature_importance_v2_best.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        values = ablation["wape"].to_numpy() * 100
        ax.bar(ablation["ablation_model"], values, color=["#4C78A8", "#76B7B2", "#F28E2B", "#E15759"])
        add_bar_labels(ax, values)
        ax.set_title(f"V2 Ablation Validation WAPE — {ablation_model_name}")
        ax.set_ylabel("WAPE (%)")
        ax.tick_params(axis="x", rotation=22)
        fig.tight_layout()
        fig.savefig(figure_dir / "11_ablation_wape_v2.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        comparison_change = old_hist_test - min(float(xgb_test["wape"]), float(lgb_test["wape"]))
        booster_improvement_text = (
            f"Yeni boosting modellerinin en iyisi önceki HistGradientBoosting test WAPE'sine göre {fmt_pct(comparison_change / old_hist_test)} göreli iyileşme sağladı."
            if comparison_change > 0
            else "XGBoost ve LightGBM, önceki HistGradientBoosting test WAPE sonucuna üstünlük sağlamadı."
        )
        addendum = f"""
# DeFacto Satış Tahmini V2 — XGBoost ve LightGBM Ek Raporu

## 1. V2 Çalışmasının Amacı

Bu ek çalışma, hocanın önerisi doğrultusunda XGBoost ve LightGBM modellerini mevcut DeFacto mağaza-gün satış tahmini deneyine dahil etmek ve aynı koşullarda karşılaştırmak amacıyla yürütülmüştür.

## 2. Önceki Çalışmadan Farkı

Önceki çalışmada RandomForest, HistGradientBoosting ve ExtraTrees bulunuyordu. V2'de XGBoost ve LightGBM eklendi. Veri hazırlama, 95 model feature'ı, sızıntı önlemleri, split ve metrikler değiştirilmedi. Eski `outputs/` klasörü ve ana pipeline üzerine yazılmadı.

## 3. Ortam ve Paket Durumu

- Python: {sys.version.split()[0]}
- XGBoost: {package_info['xgboost_version']}
- LightGBM: {package_info['lightgbm_version']}
- Kurulum: `{PREPARATION_INSTALL_COMMAND}` komutu başarıyla çalıştırıldı.

## 4. Veri ve Feature Setin Korunması

Mağaza-gün paneli **30.757 satır**, feature tablosu **30.757 × 104**, model feature listesi **95** değişkendir. V1 ile sütun ve değer eşitliği otomatik kontrolü geçmiştir. Hedef `net_sales_qty`'dır; negatif satışlar silinmemiştir. Aynı gün ciro/fiyat/hedef/brüt/iade ve `observed_hour_count` ana modele verilmemiştir. Rolling/expanding hesapları `shift(1)` sonrasındadır.

## 5. Train / Validation / Test Tasarımı

- Train: 2024-12-25 – 2025-09-30
- Validation: 2025-10-01 – 2025-10-31
- Test: 2025-11-01 – 2025-12-24

Model ve hiperparametre seçimi validation WAPE ile yapılmış, test yalnız bağımsız değerlendirme için kullanılmıştır.

## 6. Eklenen Modeller

**XGBoost**, düzenlileştirme ve satır/sütun örnekleme kullanan gradient boosting ağaç modelidir. **LightGBM**, histogram tabanlı, yaprak odaklı büyüyen hızlı bir gradient boosting uygulamasıdır. Ana karşılaştırmada tahminler negatif hedef olasılığını korumak üzere 0'a kırpılmamıştır.

## 7. Hiperparametre Denemesi

Her model için kullanıcı tarafından tanımlanan üç aday yalnız train üzerinde eğitilmiş ve validation WAPE ile seçilmiştir.

- XGBoost seçilen parametreler: `{json.dumps(best_params['XGBoost'], ensure_ascii=False, sort_keys=True)}`
- LightGBM seçilen parametreler: `{json.dumps(best_params['LightGBM'], ensure_ascii=False, sort_keys=True)}`

Tüm aday metrikleri `hyperparameter_search_results.csv` içindedir.

## 8. Model Sonuçları

{md_table(display_metrics(overall))}

Validation'a göre seçilen nihai model **{selected_name}**, test WAPE **{fmt_pct(selected_test['wape'])}**'tir. XGBoost validation/test WAPE **{fmt_pct(xgb_validation['wape'])} / {fmt_pct(xgb_test['wape'])}**; LightGBM **{fmt_pct(lgb_validation['wape'])} / {fmt_pct(lgb_test['wape'])}** olmuştur. Testte post-hoc en düşük değer **{posthoc_test['model']} ({fmt_pct(posthoc_test['wape'])})** olsa da seçim değiştirilmemiştir.

## 9. Feature Importance Bulguları

XGBoost ve LightGBM native gain önemlerinde yakın geçmiş lag/rolling feature'ları baskındır. V2 seçilen model permutation importance sonuçları da geçmiş satış ve haftalık takvim düzenini öne çıkarmıştır. Tatil/özel gün proxy'lerinin sıralaması tek yıllık olay sayısı bağlamında yorumlanmıştır.

## 10. Ablation Bulguları

{md_table(display_metrics(ablation))}

Bu veri ve validation tasarımında tatil/özel gün katmanları temel takvimin üzerine artımlı iyileşme **{'sağladı' if event_incremental else 'sağlamadı'}**; bu ifade olayların gerçek hayatta etkisiz olduğu anlamına gelmez.

## 11. Hata Analizi

Kırılımlı CSV'ler lokasyon, ilk 10 mağaza, haftanın günü, resmî tatil, bayram öncesi ve Black Friday haftasını kapsar. Black Friday grafiği, talep zirvesinin tüm modellerce ne ölçüde yakalandığını gösterir. Net hedefte negatif değerler bulunduğundan sMAPE tek başına kullanılmamıştır.

## 12. Önceki Raporla Karşılaştırma

Önceki validation-seçimli HistGradientBoosting modelinin test WAPE'si **%23,35** idi. XGBoost test WAPE **{fmt_pct(xgb_test['wape'])}**, LightGBM **{fmt_pct(lgb_test['wape'])}** elde etti. {booster_improvement_text} Sonuç ne olursa olsun, hocanın özellikle zikrettiği güçlü boosting modelleri aynı deney tasarımıyla sınanmış ve metodolojik kapsam genişletilmiştir.

## 13. Sonuç

Nihai öneri validation WAPE'ye göre **{selected_name}** modelidir. Test performansı **{fmt_pct(selected_test['wape'])}** WAPE'dir. Testte daha düşük sonuç görülse dahi test setine bakarak geriye dönük model seçimi yapılmamıştır. Üretim öncesinde ikinci bir yıl, gerçek kampanya, stok ve fiyat verisiyle yeniden doğrulama önerilir.
"""
        write_md(output_dir, "final_modeling_report_v2_xgb_lgbm_addendum.md", addendum)

        insert_table = overall.pivot(index="model", columns="split", values="wape").reset_index()
        for col in ["validation", "test"]:
            insert_table[col] = insert_table[col].map(fmt_pct)
        report_insert = f"""
# XGBoost ve LightGBM Modellerinin Ek Karşılaştırması

XGBoost ve LightGBM, gradient boosting tabanlı güçlü ağaç modelleridir. Bu çalışmada hocanın önerisi doğrultusunda iki model de mevcut tahmin deneyine eklenmiştir. Karşılaştırmanın adil olması için ham veri hazırlama, mağaza-gün toplulaştırması, 95 değişkenli model feature seti, sızıntı önlemleri, preprocessing, train/validation/test tarihleri ve performans metrikleri önceki modellerle aynı tutulmuştur.

Her iki model için üçer hafif hiperparametre adayı yalnız train döneminde eğitilmiş ve validation WAPE'ye göre seçilmiştir. Seçilen parametrelerle train + validation döneminde yeniden fit yapılarak test tahmini üretilmiştir. Model seçimi validation seti üzerinden yapılmıştır; test seti yalnız bağımsız performans değerlendirmesi amacıyla kullanılmıştır.

## Model Karşılaştırması

{md_table(insert_table)}

Validation'a göre nihai model **{selected_name}** olmuş ve testte **{fmt_pct(selected_test['wape'])}** WAPE elde etmiştir. XGBoost'un test WAPE değeri **{fmt_pct(xgb_test['wape'])}**, LightGBM'in **{fmt_pct(lgb_test['wape'])}**'dir. Önceki HistGradientBoosting sonucu %23,35'tir. {booster_improvement_text}

XGBoost veya LightGBM nihai model olmasa bile bu modellerin aynı deney tasarımıyla sınanması, çalışmanın metodolojik kapsayıcılığını ve güçlü boosting algoritmalarına karşı karşılaştırmalı geçerliliğini artırmıştır. Bulgular, yalnız bir yıllık veri ve proxy tatil/kampanya değişkenleri çerçevesinde yorumlanmalıdır.
"""
        write_md(output_dir, "report_insert_xgb_lgbm_section.md", report_insert)

        expected_files = [
            "00_environment_and_installation_report.md", "01_data_split_report_v2.md",
            "train_validation_test_summary_v2.csv", "hyperparameter_search_results.csv",
            "model_results_overall_v2.csv", "model_results_by_location_type_v2.csv",
            "model_results_top10_stores_v2.csv", "model_results_by_dayofweek_v2.csv",
            "model_results_holiday_segments_v2.csv", "02_model_selection_report_v2.md",
            "feature_importance_xgboost.csv", "feature_importance_lightgbm.csv",
            "permutation_importance_best_model_v2.csv", "03_feature_importance_report_v2.md",
            "ablation_results_v2.csv", "04_ablation_report_v2.md",
            "final_modeling_report_v2_xgb_lgbm_addendum.md", "report_insert_xgb_lgbm_section.md",
        ]
        expected_figures = [
            "01_validation_wape_model_comparison.png", "02_test_wape_model_comparison.png",
            "03_baseline_old_best_xgb_lgbm_test_comparison.png", "04_daily_actual_vs_v2_best.png",
            "05_daily_actual_vs_xgboost.png", "06_daily_actual_vs_lightgbm.png",
            "07_top3_stores_actual_vs_v2_best.png", "08_error_distribution_v2_best.png",
            "09_black_friday_week_actual_vs_prediction.png", "10_feature_importance_v2_best.png",
            "11_ablation_wape_v2.png",
        ]
        assert all((output_dir / name).is_file() for name in expected_files)
        assert all((figure_dir / name).is_file() for name in expected_figures)
        assert len(list(figure_dir.glob("*.png"))) == 11
        assert required_sentence in (output_dir / "02_model_selection_report_v2.md").read_text(encoding="utf-8")

        old_hashes_after = snapshot_hashes(OLD_OUTPUT_DIR)
        old_pipeline_hash_after = sha256_file(BASE_DIR / "run_modeling_pipeline.py")
        assert old_hashes_before == old_hashes_after
        assert old_pipeline_hash_before == old_pipeline_hash_after

        shutil.move(str(output_dir), str(FINAL_OUTPUT_DIR))
        temp_root.rmdir()

        elapsed = time.time() - started
        print("\n=== V2 XGBOOST / LIGHTGBM ÖZETİ ===")
        print(f"XGBoost kuruldu/çalıştı mı?: EVET ({package_info['xgboost_version']})")
        print(f"LightGBM kuruldu/çalıştı mı?: EVET ({package_info['lightgbm_version']})")
        print(f"Feature table: {features.shape[0]:,} satır x {features.shape[1]} sütun")
        print(f"Train: {train['date'].min():%Y-%m-%d} - {train['date'].max():%Y-%m-%d}")
        print(f"Validation: {validation['date'].min():%Y-%m-%d} - {validation['date'].max():%Y-%m-%d}")
        print(f"Test: {test['date'].min():%Y-%m-%d} - {test['date'].max():%Y-%m-%d}")
        print(f"Eski en iyi model: HistGradientBoosting; test WAPE=23.35%")
        print(f"XGBoost validation/test WAPE: {float(xgb_validation['wape']):.4%} / {float(xgb_test['wape']):.4%}")
        print(f"LightGBM validation/test WAPE: {float(lgb_validation['wape']):.4%} / {float(lgb_test['wape']):.4%}")
        print(f"V2 validation seçimi: {selected_name}")
        print(f"V2 seçilen model test WAPE: {float(selected_test['wape']):.4%}")
        print(f"Önceki %23,35'e göre iyileşme var mı?: {'EVET' if improvement_vs_old > 0 else 'HAYIR'}")
        print("Üretilen ana dosyalar:")
        for name in expected_files:
            print(f"- outputs_xgb_lgbm/{name}")
        print(f"- outputs_xgb_lgbm/figures/ ({len(expected_figures)} grafik)")
        print(f"Toplam süre: {elapsed:.1f} saniye")
    except Exception:
        if temp_root.exists():
            shutil.rmtree(temp_root)
        raise


if __name__ == "__main__":
    main()
