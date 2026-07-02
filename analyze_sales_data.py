"""DeFacto saatlik satış örnek verisi için modelleme öncesi veri denetimi.

Bu betik model kurmaz. CSV'yi inceler, kalite ve zaman serisi kontrollerini
çalıştırır, keşifsel grafikler ile beş Markdown raporu üretir.

Çalıştırma:
    py -3 analyze_sales_data.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Fact_HourlySales_StudentSample_v2.csv"
FIGURE_DIR = BASE_DIR / "figures"


def fmt_int(value: float | int) -> str:
    return f"{int(value):,}".replace(",", ".")


def fmt_num(value: float | int, decimals: int = 2) -> str:
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(value: float, decimals: int = 2) -> str:
    return f"%{fmt_num(100 * value, decimals)}"


def md_escape(value: object) -> str:
    if pd.isna(value):
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Harici `tabulate` bağımlılığı olmadan Markdown tablosu üret."""
    view = df.copy()
    if index:
        view = view.reset_index()
    headers = [md_escape(col) for col in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(md_escape(v) for v in row) + " |")
    return "\n".join(lines)


def count_table(items: Iterable[tuple[str, int]], total: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Kontrol": label, "Kayıt": fmt_int(count), "Oran": fmt_pct(count / total)}
            for label, count in items
        ]
    )


def save_text(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Girdi bulunamadı: {INPUT_FILE}")

    FIGURE_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)
    original_dtypes = raw.dtypes.astype(str)
    first_ten = raw.head(10).copy()
    row_count, raw_col_count = raw.shape

    index_columns = [c for c in raw.columns if c.lower().startswith("unnamed:")]
    df = raw.drop(columns=index_columns).copy()
    analysis_col_count = df.shape[1]

    # Tarih ve saat kontrolleri
    parsed_date = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    invalid_date_count = int(parsed_date.isna().sum())
    df["date_parsed"] = parsed_date
    time_numeric = pd.to_numeric(df["TimeId"], errors="coerce")
    invalid_time_count = int(
        (time_numeric.isna() | (time_numeric % 1 != 0) | ~time_numeric.between(0, 23)).sum()
    )
    valid_timestamp = parsed_date.notna() & time_numeric.notna() & time_numeric.between(0, 23)
    df["timestamp"] = pd.NaT
    df.loc[valid_timestamp, "timestamp"] = (
        parsed_date[valid_timestamp]
        + pd.to_timedelta(time_numeric[valid_timestamp].astype(int), unit="h")
    )

    valid_dates = parsed_date.dropna()
    min_date = valid_dates.min()
    max_date = valid_dates.max()
    expected_dates = pd.date_range(min_date, max_date, freq="D")
    observed_dates = pd.DatetimeIndex(valid_dates.unique()).sort_values()
    missing_global_dates = expected_dates.difference(observed_dates)
    date_span_days = len(expected_dates)

    # Mağaza bazlı kapsam ve karma granülerlik
    store_time = (
        df.groupby("StoreNameMasked", dropna=False)
        .agg(
            rows=("TimeId", "size"),
            active_dates=("date_parsed", "nunique"),
            distinct_time_ids=("TimeId", "nunique"),
            min_time=("TimeId", "min"),
            max_time=("TimeId", "max"),
        )
        .sort_index()
    )
    store_time["only_time_zero"] = (
        (store_time["distinct_time_ids"] == 1) & (store_time["min_time"] == 0)
    )
    daily_only_stores = store_time.index[store_time["only_time_zero"]].tolist()
    multi_time_stores = store_time.index[store_time["distinct_time_ids"] > 1].tolist()
    isolated_single_time_stores = int(
        ((store_time["distinct_time_ids"] == 1) & ~store_time["only_time_zero"]).sum()
    )

    store_span_rows: list[dict[str, object]] = []
    for store, group in df.dropna(subset=["date_parsed"]).groupby("StoreNameMasked"):
        first = group["date_parsed"].min()
        last = group["date_parsed"].max()
        expected = (last - first).days + 1
        observed = group["date_parsed"].nunique()
        store_span_rows.append(
            {
                "StoreNameMasked": store,
                "first_date": first,
                "last_date": last,
                "expected_days_in_active_span": expected,
                "observed_days": observed,
                "missing_days_in_active_span": expected - observed,
            }
        )
    store_spans = pd.DataFrame(store_span_rows)
    total_store_span_gaps = int(store_spans["missing_days_in_active_span"].sum())
    stores_with_internal_gaps = int((store_spans["missing_days_in_active_span"] > 0).sum())

    # Ham saatlik eksen: mağazaların kapalı olduğu saatler beklenen sıfır mı, eksik mi bilinmiyor.
    expected_timestamps = pd.date_range(min_date, max_date + pd.Timedelta(hours=23), freq="h")
    observed_timestamps = pd.DatetimeIndex(df["timestamp"].dropna().unique()).sort_values()
    missing_global_timestamps = expected_timestamps.difference(observed_timestamps)

    # Eksik veri
    missing = pd.DataFrame(
        {
            "Değişken": raw.columns,
            "Eksik değer": [int(raw[c].isna().sum()) for c in raw.columns],
            "Eksik oranı": [fmt_pct(raw[c].isna().mean()) for c in raw.columns],
        }
    )

    # Tekrar ve anahtar bütünlüğü
    exact_duplicates = int(raw.duplicated().sum())
    key_cols = ["Date", "TimeId", "StoreNameMasked"]
    duplicate_key_rows = int(df.duplicated(key_cols, keep=False).sum())
    duplicate_key_groups = int(
        (df.groupby(key_cols, dropna=False).size() > 1).sum()
    )
    date_store_sizes = df.groupby(["Date", "StoreNameMasked"], dropna=False).size()
    date_store_repeated_groups = int((date_store_sizes > 1).sum())
    date_store_repeated_rows = int(date_store_sizes[date_store_sizes > 1].sum())

    store_metadata = df.groupby("StoreNameMasked", dropna=False).agg(
        county_count=("County", "nunique"),
        location_count=("LocationName", "nunique"),
    )
    stores_multi_county = int((store_metadata["county_count"] > 1).sum())
    stores_multi_location = int((store_metadata["location_count"] > 1).sum())

    # Satış kalitesi, negatifler ve uç değerler
    qty = df["sales_qty"]
    amount = df["sales_amount_try"]
    qty_negative = int((qty < 0).sum())
    qty_zero = int((qty == 0).sum())
    amount_negative = int((amount < 0).sum())
    amount_zero = int((amount == 0).sum())
    both_negative = int(((qty < 0) & (amount < 0)).sum())
    negative_mismatch = int((((qty < 0) & (amount >= 0)) | ((amount < 0) & (qty >= 0))).sum())
    zero_qty_nonzero_amount = int(((qty == 0) & (amount != 0)).sum())
    positive_qty_zero_amount = int(((qty > 0) & (amount == 0)).sum())

    outlier_stats: dict[str, dict[str, float | int]] = {}
    for col in ["sales_qty", "sales_amount_try"]:
        series = df[col].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_stats[col] = {
            "q1": float(q1),
            "q3": float(q3),
            "lower": float(lower),
            "upper": float(upper),
            "low_count": int((series < lower).sum()),
            "high_count": int((series > upper).sum()),
            "p99": float(series.quantile(0.99)),
            "above_p99": int((series > series.quantile(0.99)).sum()),
        }

    df["derived_unit_value_try"] = np.where(qty > 0, amount / qty, np.nan)
    valid_unit_value = df.loc[
        (qty > 0) & (amount >= 0) & np.isfinite(df["derived_unit_value_try"]),
        "derived_unit_value_try",
    ]

    # Keşifsel özetler
    daily = (
        df.groupby("date_parsed", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            active_stores=("StoreNameMasked", "nunique"),
            records=("StoreNameMasked", "size"),
        )
        .dropna(subset=["date_parsed"])
        .sort_values("date_parsed")
    )
    daily["qty_ma7"] = daily["sales_qty"].rolling(7, min_periods=1).mean()
    daily["amount_ma7"] = daily["sales_amount_try"].rolling(7, min_periods=1).mean()

    df["month"] = df["date_parsed"].dt.to_period("M").astype("string")
    monthly = (
        df.groupby("month", as_index=False, observed=True)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            active_stores=("StoreNameMasked", "nunique"),
            record_count=("StoreNameMasked", "size"),
        )
        .sort_values("month")
    )

    weekday_names = {
        0: "Pazartesi",
        1: "Salı",
        2: "Çarşamba",
        3: "Perşembe",
        4: "Cuma",
        5: "Cumartesi",
        6: "Pazar",
    }
    df["weekday_no"] = df["date_parsed"].dt.dayofweek
    weekday = (
        df.groupby("weekday_no", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            distinct_days=("date_parsed", "nunique"),
        )
        .sort_values("weekday_no")
    )
    weekday["weekday"] = weekday["weekday_no"].map(weekday_names)
    weekday["avg_daily_qty"] = weekday["sales_qty"] / weekday["distinct_days"]
    weekday["avg_daily_amount"] = weekday["sales_amount_try"] / weekday["distinct_days"]

    store_sales = (
        df.groupby("StoreNameMasked", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            active_days=("date_parsed", "nunique"),
            records=("TimeId", "size"),
        )
    )
    top_stores_qty = store_sales.nlargest(10, "sales_qty")
    top_stores_amount = store_sales.nlargest(10, "sales_amount_try")
    county_sales = (
        df.groupby("County", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            store_count=("StoreNameMasked", "nunique"),
        )
        .nlargest(10, "sales_qty")
    )
    location_sales = (
        df.groupby("LocationName", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            store_count=("StoreNameMasked", "nunique"),
        )
        .sort_values("sales_qty", ascending=False)
    )

    hourly_capable = df[df["StoreNameMasked"].isin(multi_time_stores)]
    hourly_profile = (
        hourly_capable.groupby("TimeId", as_index=False)
        .agg(
            sales_qty=("sales_qty", "sum"),
            sales_amount_try=("sales_amount_try", "sum"),
            record_count=("TimeId", "size"),
        )
        .sort_values("TimeId")
    )

    # Grafikler
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(daily["date_parsed"], daily["sales_qty"], color="#9DB7D5", lw=0.9, label="Günlük")
    axes[0].plot(daily["date_parsed"], daily["qty_ma7"], color="#174A7E", lw=2, label="7 günlük ortalama")
    axes[0].set_ylabel("Satış adedi")
    axes[0].legend(frameon=False)
    axes[1].plot(daily["date_parsed"], daily["sales_amount_try"], color="#F4B183", lw=0.9, label="Günlük")
    axes[1].plot(daily["date_parsed"], daily["amount_ma7"], color="#C65911", lw=2, label="7 günlük ortalama")
    axes[1].set_ylabel("Satış tutarı (TRY)")
    axes[1].legend(frameon=False)
    fig.suptitle("Günlük Satış Trendi")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "daily_sales_trend.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].bar(monthly["month"], monthly["sales_qty"], color="#4C78A8")
    axes[0].set_ylabel("Satış adedi")
    axes[1].bar(monthly["month"], monthly["sales_amount_try"], color="#F28E2B")
    axes[1].set_ylabel("Satış tutarı (TRY)")
    axes[1].tick_params(axis="x", rotation=45)
    fig.suptitle("Aylara Göre Toplam Satış")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monthly_sales.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(weekday["weekday"], weekday["avg_daily_qty"], color="#59A14F")
    axes[0].set_title("Ortalama günlük satış adedi")
    axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(weekday["weekday"], weekday["avg_daily_amount"], color="#E15759")
    axes[1].set_title("Ortalama günlük satış tutarı")
    axes[1].tick_params(axis="x", rotation=35)
    fig.suptitle("Haftanın Günlerine Göre Satış")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "weekday_sales.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    qty_top_plot = top_stores_qty.sort_values("sales_qty")
    amt_top_plot = top_stores_amount.sort_values("sales_amount_try")
    axes[0].barh(qty_top_plot["StoreNameMasked"], qty_top_plot["sales_qty"], color="#4C78A8")
    axes[0].set_title("Satış adedine göre ilk 10")
    axes[1].barh(amt_top_plot["StoreNameMasked"], amt_top_plot["sales_amount_try"], color="#F28E2B")
    axes[1].set_title("Satış tutarına göre ilk 10")
    fig.suptitle("En Çok Satan Mağazalar")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "top_stores.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    positive_qty = qty[qty > 0]
    positive_amount = amount[amount > 0]
    axes[0, 0].hist(np.log1p(positive_qty), bins=60, color="#4C78A8")
    axes[0, 0].set_title("log(1 + pozitif satış adedi)")
    axes[0, 1].boxplot(qty.dropna(), vert=False, showfliers=False)
    axes[0, 1].set_title("Satış adedi (uçlar gizli kutu grafiği)")
    axes[1, 0].hist(np.log1p(positive_amount), bins=60, color="#F28E2B")
    axes[1, 0].set_title("log(1 + pozitif satış tutarı)")
    axes[1, 1].boxplot(amount.dropna(), vert=False, showfliers=False)
    axes[1, 1].set_title("Satış tutarı (uçlar gizli kutu grafiği)")
    fig.suptitle("Satış Dağılımları")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "sales_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(hourly_profile["TimeId"], hourly_profile["sales_qty"], color="#76B7B2")
    ax.set_xticks(range(24))
    ax.set_xlabel("TimeId (saat)")
    ax.set_ylabel("Toplam satış adedi")
    ax.set_title("Birden Fazla Saat Dilimi Bulunan Mağazalarda Saatlik Profil")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "hourly_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Tablo biçimlemeleri
    head_display = first_ten.copy()
    head_display["sales_amount_try"] = head_display["sales_amount_try"].map(lambda x: fmt_num(x, 2))

    dtype_rows = []
    for col in raw.columns:
        if col in index_columns:
            role = "Teknik indeks"
            importance = "Model girdisi değildir; kaldırılmalı."
        elif col == "Date":
            role = "Tarih"
            importance = "Zaman sırası, gecikme ve takvim özelliklerinin temelidir; kritik."
        elif col == "TimeId":
            role = "Sayısal / saat kategorisi"
            importance = "Saat içi desen için önemlidir; günlük hedefte takvim anahtarına dönüşür."
        elif col in ["County", "LocationName", "StoreNameMasked"]:
            role = "Kategorik"
            importance = {
                "County": "Bölgesel talep farklarını açıklar; yeni/küçük gruplarda dikkat.",
                "LocationName": "Mağaza formatı ve ziyaretçi trafiği için yararlı.",
                "StoreNameMasked": "Panel serisi kimliği ve mağaza sabit etkileri için kritik.",
            }[col]
        elif col == "sales_qty":
            role = "Sayısal (adet)"
            importance = "Birincil tahmin hedefi adayı; negatif iadeler ayrıca işlenmeli."
        else:
            role = "Sayısal (parasal)"
            importance = "Alternatif hedef; enflasyon/fiyat etkisine açık. Aynı dönem hedefi tahmininde özellik olarak sızıntı yaratır."
        dtype_rows.append(
            {
                "Değişken": col,
                "Ham veri tipi": original_dtypes[col],
                "Analitik tür": role,
                "Benzersiz değer": fmt_int(raw[col].nunique(dropna=True)),
                "Tahminleme önemi": importance,
            }
        )
    variable_table = pd.DataFrame(dtype_rows)

    sales_summary = pd.DataFrame(
        [
            {
                "Değişken": col,
                "Toplam": fmt_num(df[col].sum(), 2),
                "Ortalama": fmt_num(df[col].mean(), 2),
                "Std. sapma": fmt_num(df[col].std(), 2),
                "Minimum": fmt_num(df[col].min(), 2),
                "Medyan": fmt_num(df[col].median(), 2),
                "%99": fmt_num(df[col].quantile(0.99), 2),
                "Maksimum": fmt_num(df[col].max(), 2),
            }
            for col in ["sales_qty", "sales_amount_try"]
        ]
    )

    monthly_display = monthly.copy()
    monthly_display.columns = ["Ay", "Satış adedi", "Satış tutarı (TRY)", "Aktif mağaza", "Kayıt"]
    for col in ["Satış adedi", "Aktif mağaza", "Kayıt"]:
        monthly_display[col] = monthly_display[col].map(fmt_int)
    monthly_display["Satış tutarı (TRY)"] = monthly_display["Satış tutarı (TRY)"].map(lambda x: fmt_num(x, 2))

    weekday_display = weekday[["weekday", "distinct_days", "avg_daily_qty", "avg_daily_amount"]].copy()
    weekday_display.columns = ["Gün", "Gün sayısı", "Ort. günlük adet", "Ort. günlük tutar (TRY)"]
    weekday_display["Gün sayısı"] = weekday_display["Gün sayısı"].map(fmt_int)
    weekday_display["Ort. günlük adet"] = weekday_display["Ort. günlük adet"].map(lambda x: fmt_num(x, 2))
    weekday_display["Ort. günlük tutar (TRY)"] = weekday_display["Ort. günlük tutar (TRY)"].map(lambda x: fmt_num(x, 2))

    def rank_display(frame: pd.DataFrame, name_col: str) -> pd.DataFrame:
        result = frame[[name_col, "sales_qty", "sales_amount_try"]].copy()
        result.columns = ["Birim", "Satış adedi", "Satış tutarı (TRY)"]
        result["Satış adedi"] = result["Satış adedi"].map(fmt_int)
        result["Satış tutarı (TRY)"] = result["Satış tutarı (TRY)"].map(lambda x: fmt_num(x, 2))
        return result

    # Rapor 1: genel görünüm
    overview = f"""
# Veri Seti Genel Görünümü

## Kapsam

- Kaynak dosya: `{INPUT_FILE.name}`
- Satır sayısı: **{fmt_int(row_count)}**
- Ham sütun sayısı: **{raw_col_count}**
- Analitik sütun sayısı: **{analysis_col_count}** (`{', '.join(index_columns)}` teknik indeks olarak çıkarıldığında)
- Tarih aralığı: **{min_date:%Y-%m-%d} – {max_date:%Y-%m-%d}** ({fmt_int(date_span_days)} takvim günü)
- Mağaza: **{fmt_int(df['StoreNameMasked'].nunique())}**, il/kod: **{fmt_int(df['County'].nunique())}**, lokasyon tipi: **{fmt_int(df['LocationName'].nunique())}**
- Satır düzeyi: görünürde **mağaza × tarih × TimeId**; doğal anahtar bu üçlüdür.

## Değişkenler ve rolleri

{md_table(variable_table)}

## İlk 10 gözlem

{md_table(head_display)}

## İlk yapısal değerlendirme

Veri ürün/SKU veya kategori kırılımı içermiyor; dolayısıyla ürün ya da kategori bazlı talep tahmini bu dosyayla mümkün değildir. Mevcut en ayrıntılı panel, mağaza-saat düzeyidir. Bununla birlikte granülerlik mağazalar arasında homojen değildir: **{fmt_int(len(daily_only_stores))} mağaza yalnız `TimeId=0` ile günlük tek kayıt**, **{fmt_int(len(multi_time_stores))} mağaza birden fazla saat dilimi** taşır. Ayrıca tek bir farklı saatte yalnız bir kaydı olan **{isolated_single_time_stores}** mağaza vardır. Bu nedenle ham satırları doğrudan tek bir “tam saatlik panel” kabul etmek doğru değildir.
"""
    save_text(BASE_DIR / "data_overview.md", overview)

    # Rapor 2: kalite
    negative_table = count_table(
        [
            ("sales_qty < 0", qty_negative),
            ("sales_qty = 0", qty_zero),
            ("sales_amount_try < 0", amount_negative),
            ("sales_amount_try = 0", amount_zero),
            ("Adet ve tutar birlikte negatif", both_negative),
            ("Negatif işaret uyumsuzluğu", negative_mismatch),
            ("Adet 0, tutar sıfır değil", zero_qty_nonzero_amount),
            ("Adet pozitif, tutar 0", positive_qty_zero_amount),
        ],
        row_count,
    )
    outlier_table = pd.DataFrame(
        [
            {
                "Değişken": col,
                "IQR alt sınır": fmt_num(stats["lower"], 2),
                "IQR üst sınır": fmt_num(stats["upper"], 2),
                "Alt uç": fmt_int(stats["low_count"]),
                "Üst uç": fmt_int(stats["high_count"]),
                "%99 eşiği": fmt_num(stats["p99"], 2),
                "%99 üstü": fmt_int(stats["above_p99"]),
            }
            for col, stats in outlier_stats.items()
        ]
    )
    quality = f"""
# Veri Kalitesi Raporu

## Eksik veri

{md_table(missing)}

Ham sütunlarda klasik `NaN` eksikliği yoktur. Bu iyi görünse de **kayıt yokluğu ile gerçek sıfır satış aynı şey değildir**. Özellikle mağaza-saat panelindeki bulunmayan satırlar, stok yokluğu, mağazanın kapalı olması, sistem kaydı oluşmaması veya gerçek sıfır satış olabilir; veri sözlüğü olmadan sıfıra çevrilmemelidir.

## Tarih ve zaman kalitesi

- `Date` değerlerinin **{fmt_int(row_count - invalid_date_count)}** tanesi `%Y-%m-%d` biçimiyle ayrıştırıldı; hatalı/ayrıştırılamayan tarih: **{fmt_int(invalid_date_count)}**.
- `TimeId` için 0–23 dışında, kesirli veya ayrıştırılamayan kayıt: **{fmt_int(invalid_time_count)}**.
- Global günlük eksen {min_date:%Y-%m-%d}–{max_date:%Y-%m-%d} arasında **{fmt_int(len(missing_global_dates))} eksik gün** içeriyor.
- Buna karşın mağazaların kendi ilk-son gözlem aralıklarında toplam **{fmt_int(total_store_span_gaps)} mağaza-gün boşluğu** var; **{fmt_int(stores_with_internal_gaps)}/{fmt_int(store_time.shape[0])} mağazada** en az bir iç boşluk bulunuyor.
- Tüm 24 saat × 365 gün ekseninde global olarak hiç satır bulunmayan **{fmt_int(len(missing_global_timestamps))}/{fmt_int(len(expected_timestamps))} tarih-saat** vardır. Bu değer çalışma saatleri nedeniyle yapısal olabilir; “eksik” etiketi veri sözlüğü/mağaza takvimiyle doğrulanmalıdır.
- Karma granülerlik: **{fmt_int(len(daily_only_stores))} mağaza yalnız günlük `TimeId=0` kaydı taşırken {fmt_int(len(multi_time_stores))} mağazada birden fazla saat vardır.** Saatlik model kurulmadan önce bu iki evren ayrılmalıdır.

## Satış değişkenleri

Dosyada doğrudan bulunan satış alanları `sales_qty` (adet) ve `sales_amount_try` (TRY tutar) alanlarıdır. Fiyat, indirim, kampanya, stok, ürün ve kategori alanları yoktur. `sales_amount_try / sales_qty` ile türetilebilen birim değer, sadece pozitif adet ve negatif olmayan tutarda tanımlandığında medyan **{fmt_num(valid_unit_value.median(), 2)} TRY**’dir; bu gerçek liste fiyatı değildir.

{md_table(sales_summary)}

### Negatif, sıfır ve tutarlılık kontrolleri

{md_table(negative_table)}

**{fmt_int(both_negative)} kayıtta adet ve tutarın birlikte negatif olması iadeyle uyumlu güçlü bir işarettir**, fakat kesin sınıflandırma için işlem tipi alanı gerekir. İşaretleri uyumsuz **{fmt_int(negative_mismatch)} kayıt** ayrı incelenmelidir. Negatifleri doğrudan silmek net talebi/yükümlülüğü yapay olarak yükseltir; en azından “satış” ve “iade” bileşenleri ayrıştırılmalıdır.

### Uç değerler

{md_table(outlier_table)}

IQR yöntemi bu sağa çarpık perakende dağılımında yüksek sayıda gözlemi uç olarak işaretleyebilir; bunlar otomatik silinmemelidir. Önce özel gün, kampanya, mağaza tipi, günlük-kayıt/saatlik-kayıt farkı ve veri hatası açısından doğrulanmalıdır. Model değerlendirmesinde MAE/WAPE gibi dayanıklı ölçüler, RMSE ile birlikte raporlanmalıdır.

## Tekrarlı kayıt ve anahtar kontrolü

- Tam satır tekrarı: **{fmt_int(exact_duplicates)}**.
- `Date + TimeId + StoreNameMasked` anahtarında tekrar eden grup: **{fmt_int(duplicate_key_groups)}**; bu gruplardaki satır: **{fmt_int(duplicate_key_rows)}**.
- `Date + StoreNameMasked` düzeyinde birden çok satırlı grup: **{fmt_int(date_store_repeated_groups)}** (toplam {fmt_int(date_store_repeated_rows)} satır). Bunlar çoğunlukla farklı saatlerdir ve ham veri tekrarı değildir.
- Birden fazla `County` ile eşleşen mağaza: **{fmt_int(stores_multi_county)}**; birden fazla `LocationName` ile eşleşen mağaza: **{fmt_int(stores_multi_location)}**.

Doğal saatlik anahtarda tekrar yoktur. Günlük mağaza modeli kurulacaksa farklı `TimeId` satırları **toplanmalıdır**; saatlik modelde ise toplanmamalıdır. Ürün/kategori alanı bulunmadığından istenen “tarih + ürün + mağaza/kategori” kontrolünün ürün tarafı uygulanamaz.
"""
    save_text(BASE_DIR / "data_quality_report.md", quality)

    # Rapor 3: keşifsel analiz
    best_weekday_qty = weekday.loc[weekday["avg_daily_qty"].idxmax(), "weekday"]
    best_month_qty = monthly.loc[monthly["sales_qty"].idxmax(), "month"]
    eda = f"""
# Keşifsel Analiz

Tüm toplamlar net değerlerdir; negatif iade benzeri kayıtlar toplamdan düşer. Saatlik profil dışında rapor, karma saat/gün yapısını güvenli biçimde karşılaştırmak için günlük toplamları esas alır.

## Zaman içinde satış trendi

![Günlük satış trendi](figures/daily_sales_trend.png)

Günlük seri {fmt_int(len(daily))} gözlem içerir. Ortalama günlük satış **{fmt_num(daily['sales_qty'].mean(), 2)} adet**, medyan **{fmt_num(daily['sales_qty'].median(), 2)} adet**; ortalama günlük tutar **{fmt_num(daily['sales_amount_try'].mean(), 2)} TRY**’dir. Grafik 7 günlük hareketli ortalamayı da gösterir; belirgin sıçramalar kampanya/özel gün alanı olmadığı için açıklayıcı değişkenlerle doğrulanamamaktadır.

## Aylara göre satış

![Aylık satış](figures/monthly_sales.png)

{md_table(monthly_display)}

Net satış adedinin en yüksek olduğu ay **{best_month_qty}**’dır. İlk ve son ay tam aya karşılık gelmediği için aylık kıyaslarda dönem sınırları göz önünde tutulmalıdır.

## Haftanın günlerine göre satış

![Haftanın günleri](figures/weekday_sales.png)

{md_table(weekday_display)}

Gün sayısına bölünmüş ortalamaya göre en yüksek satış adedi **{best_weekday_qty}** gününde görülür. Bu fark yalnız takvim etkisi değildir; kampanya ve tatil etkileri de içinde olabilir.

## En çok satan mağazalar

![En çok satan mağazalar](figures/top_stores.png)

### Satış adedine göre ilk 10

{md_table(rank_display(top_stores_qty, 'StoreNameMasked'))}

### Satış tutarına göre ilk 10

{md_table(rank_display(top_stores_amount, 'StoreNameMasked'))}

## İl/kod ve lokasyon tipi

### Satış adedine göre ilk 10 il/kod

{md_table(rank_display(county_sales, 'County'))}

### Lokasyon tipi

{md_table(rank_display(location_sales, 'LocationName'))}

Ürün ve kategori alanı olmadığından en çok satan ürün/kategori listesi üretilemez. `County` değerleri maskeli olduğundan dış demografi veya tatil verisiyle eşleştirme için ayrıca anahtar sözlüğü gerekir.

## Saatlik desen

![Saatlik profil](figures/hourly_profile.png)

Grafik yalnız birden fazla `TimeId` değeri bulunan **{fmt_int(len(multi_time_stores))} mağazayı** kapsar; günlük tek kayıtlı mağazalar `TimeId=0` sütununu yapay biçimde büyütmesin diye dışarıda bırakılmıştır. Yine de gece saatlerindeki düşük/seyrek kayıtların kapalı saat mi, gerçek sıfır mı olduğu mağaza çalışma saatleriyle doğrulanmalıdır.

## Dağılım ve uç değerler

![Satış dağılımları](figures/sales_distribution.png)

Hem adet hem tutar belirgin biçimde sağa çarpıktır. Satır düzeyinde maksimum satış **{fmt_int(qty.max())} adet** ve **{fmt_num(amount.max(), 2)} TRY**’dir. Negatif uçlar iadelerle uyumlu olabilir. Log dönüşümü yalnız pozitif değerlerde görselleştirme amacıyla kullanılmıştır; negatif iadeler için modelleme öncesi ayrı hedef/bileşen yaklaşımı gerekir.
"""
    save_text(BASE_DIR / "exploratory_analysis.md", eda)

    # Rapor 4: tahminleme uygunluğu
    feasibility = f"""
# Satış Tahminleme Uygunluğu Raporu

## Kısa karar

**Bu veriyle tahminleme yapılabilir; ancak güvenilir ilk çalışma saatlik değil, mağaza × gün düzeyinde net satış adedi tahmini olmalıdır.** Veri bir tam yıl ({min_date:%Y-%m-%d}–{max_date:%Y-%m-%d}, {fmt_int(date_span_days)} gün) kapsar. Bu uzunluk haftalık mevsimselliği öğrenmek için yeterli, yıllık mevsimselliği ve yıl-yıl genellenebilirliği sınamak için yetersizdir.

## Önerilen hedef ve granülerlik

1. **Birincil hedef:** mağaza-gün düzeyinde `sales_qty` toplamı. Adet hedefi, TRY tutarına göre fiyat/enflasyon değişiminden daha az etkilenir ve mevcut karma saatlik/günlük yapıyı ortak zeminde birleştirir.
2. **İkincil hedef:** günlük toplam `sales_qty`; akademik baseline ve veri boru hattı doğrulaması için en kolay seridir, fakat mağaza heterojenliğini gizler.
3. **Alternatif iş hedefi:** mağaza-gün `sales_amount_try`; fiyat ve kampanya verisi olmadan yorumlanabilirliği daha düşüktür.
4. **Şimdilik önerilmez:** tek bir birleşik mağaza-saat modeli. **{fmt_int(len(daily_only_stores))} mağaza yalnız günlük kayıt taşır ve eksik saatlerin anlamı bilinmez.**
5. **Mümkün değil:** ürün/kategori bazlı tahmin; bu boyutlar veri setinde yoktur.

Mağaza-gün paneli yine çok seyrek veya bazı mağazaların geçmişi kısa çıkarsa lokasyon tipi ya da `County` düzeyine toplulaştırma yapılabilir. Ancak toplulaştırma kararı yalnız hata düşürdüğü için değil, iş kararının hangi seviyede alındığına göre verilmelidir.

## Başlıca riskler

| Risk | Bu veride gözlem | Etki / önlem |
| --- | --- | --- |
| Eksik tarih | Global gün eksikliği {fmt_int(len(missing_global_dates))}; mağaza aktif aralıklarında {fmt_int(total_store_span_gaps)} boş mağaza-gün | Mağaza takvimiyle “kapalı / veri yok / sıfır talep” ayrılmalı. |
| Karma granülerlik | {fmt_int(len(daily_only_stores))} günlük-only, {fmt_int(len(multi_time_stores))} çok-saatli mağaza | Günlük toplulaştırma veya ayrı model evrenleri. |
| Stok yokluğu | Stok alanı yok | Gözlenen sıfır satış bastırılmış talep olabilir; stok/raf bulunurluğu eklenmeli. |
| Kampanya/indirim | Alan yok | Sıçramalar açıklanamaz; promosyon takvimi ve indirim oranı eklenmeli. |
| İade | {fmt_int(both_negative)} adet+tutar birlikte negatif kayıt | Net/gross satış ve iade ayrı hedef/özellik olarak tasarlanmalı. |
| Veri sızıntısı | Aynı satır `sales_amount_try` ve türetilmiş birim değer | `sales_qty` hedeflenirken tahmin anında bilinmeyen aynı dönem tutarı/fiyatı özellik yapılmamalı. |
| Kısa seri | Yalnız {fmt_int(date_span_days)} gün | Yıllık mevsimsellik güvenilir ölçülemez; yalnız bir yıllık backtest dikkatli yorumlanmalı. |
| Yaşam döngüsü | Bazı mağazalarda kısa/seyrek geçmiş; ürün kimliği yok | Açılış/kapanış ile veri kesintisi ayrılmalı; ürün yaşam döngüsü analiz edilemez. |
| Enflasyon/fiyat | TRY tutarı nominal | Ciro hedefinde fiyat endeksi veya sabit fiyatlı ciro düşünülmeli. |
| Özel gün/tatil | Alan yok | Resmî tatil, bayram ve maaş günü gibi takvim özellikleri eklenmeli. |

## Uygun model aileleri

- **Baseline 1 (zorunlu):** mağaza-gün için mevsimsel naif, `ŷ(t)=y(t-7)`. Daha kısa geçmişte son gözlem veya son 7 gün ortalaması geri dönüş kuralı olabilir.
- **Baseline 2:** 7 ve 28 günlük hareketli ortalama/medyan; mağaza bazında.
- **İstatistiksel:** yeterli geçmişi olan toplulaştırılmış serilerde ETS/Holt-Winters veya SARIMA. Bir yıllık veri nedeniyle yıllık mevsimsellik eklenmemeli.
- **Makine öğrenmesi:** gecikmeler ve yuvarlanan istatistiklerle HistGradientBoosting/Random Forest; mümkünse LightGBM/CatBoost (ek bağımlılık) ve mağaza kimliği/kategorileri. Zaman sırasını bozan rastgele train-test bölmesi yapılmamalı.
- **Seyrek talep varsa:** Croston/SBA/TSB yalnız gerçekten aralıklı serilerde ve sıfırların gerçek talep sıfırı olduğu doğrulandıktan sonra.

## Önerilen ilk baseline

İlk akademik karşılaştırma **mağaza-gün net satış adedi üzerinde haftalık mevsimsel naif modeldir (`lag=7`)**. Değerlendirme, son 8–12 haftayı kapsayan genişleyen pencere (rolling-origin) ile yapılmalı; MAE, WAPE ve bias raporlanmalıdır. MAPE, sıfır/negatif hedeflerde kararsız olduğu için ana metrik olmamalıdır.

## Akademik yöntem akışı

1. Veri sözlüğü, `TimeId=0`, iade, mağaza çalışma saati ve sıfır satış semantiğini doğrula.
2. Ham veriyi değişmez katmanda tut; teknik indeks sütununu kaldır; tarih/saat ve doğal anahtarı doğrula.
3. İade politikasını tanımla; net satış, pozitif satış ve iade serilerini ayrı üret.
4. Mağaza-gün panelini oluştur; eksik mağaza-günleri iş kurallarıyla etiketle, körlemesine sıfırlama yapma.
5. EDA: trend, haftalık mevsimsellik, kırılma, mağaza heterojenliği, uç değer ve sıfır oranı.
6. Son 8–12 haftayı zaman bazlı test dönemi yap; test verisinden hiçbir dönüşüm parametresi öğrenme.
7. Mevsimsel naif ve hareketli ortalama baselinelarını kur; sonra istatistiksel ve ML modellerini aynı kesitlerde kıyasla.
8. Gecikme/rolling özelliklerini yalnız geçmiş veriden üret; aynı gün satış tutarı/birim değer gibi sızıntılı alanları dışla.
9. MAE, WAPE, RMSE ve bias'ı toplamda ve mağaza/lokasyon kırılımında raporla; Diebold-Mariano testi ancak varsayımlar ve örneklem uygunsa eklenebilir.
10. Hata analizi, ablation (takvim/mağaza özellik katkısı), sağlamlık kontrolü ve sınırlılıklarla sonucu tamamla.
"""
    save_text(BASE_DIR / "forecasting_feasibility_report.md", feasibility)

    # Rapor 5: temiz veri önerileri
    clean_recommendations = f"""
# Temiz Veri Önerileri

## Önerilen hedef tablo

İlk modelleme tablosunun bir satırı **`date × StoreNameMasked`** olmalıdır:

| Alan | Üretim kuralı | Not |
| --- | --- | --- |
| `date` | `Date` ayrıştırılmış tarih | Sıralama ve bölme anahtarı |
| `store_id` | `StoreNameMasked` | Maskeli kimlik korunur |
| `county` | Mağaza eşlemesi | Mağaza içinde değişiyorsa boyut tablosuyla tarihçeli yönetim |
| `location_type` | `LocationName` | Kategorik özellik |
| `net_sales_qty` | Gün içindeki `sales_qty` toplamı | Önerilen hedef |
| `net_sales_amount_try` | Gün içindeki tutar toplamı | İkincil hedef/raporlama |
| `gross_positive_qty` | Yalnız pozitif adetlerin toplamı | İadeden arındırılmış talebe yaklaşım |
| `return_qty_abs` | Negatif adetlerin mutlak toplamı | Ayrı iade bileşeni |
| `observed_hour_count` | Gün içindeki benzersiz `TimeId` sayısı | Veri kapsamı göstergesi; tahmin anında yalnız geçmişi kullanılmalı |
| `record_grain_type` | `daily_only` / `multi_time` | Karma granülerliği izlemek için |
| `is_observed` | Ham satır var mı? | Sonradan eklenen takvim satırını gerçek kayıttan ayırır |

## Temizleme kararları

1. **`{', '.join(index_columns)}` sütununu kaldır.** Değerleri 0–{fmt_int(row_count - 1)} arasında benzersiz teknik sıra numarasıdır; tahmin sinyali değildir.
2. `Date` alanını `datetime64[ns]`, `TimeId` alanını 0–23 tamsayı olarak doğrula; `timestamp = Date + TimeId saat` yalnız saatlik alt evrende kullan.
3. Doğal anahtar olarak `Date + TimeId + StoreNameMasked` için benzersizlik kısıtı koy. Mevcut tekrar sayısı **{fmt_int(duplicate_key_groups)}** gruptur.
4. Günlük model için saatleri topla. Ancak günlük tek kayıtlı **{fmt_int(len(daily_only_stores))} mağazayı** eksik 23 saatle genişletip sıfıra doldurma.
5. Negatif kayıtları silme. `net_sales`, `gross_positive_sales` ve `returns_abs` alanlarını ayrı üret; **{fmt_int(negative_mismatch)} işaret uyumsuz kaydı** veri sahibiyle incele.
6. IQR dışındaki değerleri otomatik winsorize etme. Önce kampanya/özel gün ve mağaza günlük-vs-saatlik kayıt tipiyle açıkla; doğrulanmış veri hatasında düzeltme/etiketleme uygula.
7. Eksik mağaza-günleri takvimle eklerken `is_observed=0` bırak. Yalnız mağazanın açık ve stokta olduğu doğrulanırsa hedefi 0 yap; aksi halde eksik/kapalı/stok-yok etiketleri kullan.
8. `sales_qty` hedeflenirken aynı gün `sales_amount_try` veya `sales_amount_try / sales_qty` özellik olarak kullanılmamalı. Gelecekte bilinen planlı fiyat/indirim ayrı kaynaktan gelirse kullanılabilir.
9. Kategorileri one-hot/target encoding ile işlerken kodlayıcıyı yalnız eğitim kesitinde öğren; yüksek kardinaliteli mağaza kimliğinde sızıntısız çapraz doğrulama veya yerel mağaza modelleri değerlendir.
10. Ham, temiz günlük panel ve model özellik tablosunu ayrı katmanlarda, sürümlenmiş veri sözlüğü ve QA sonuçlarıyla sakla.

## Eklenmesi en değerli alanlar

- Ürün/SKU ve kategori hiyerarşisi
- Mağaza çalışma takvimi ve açılış/kapanış tarihleri
- Stok, stokta-yok bayrağı ve teslimat
- Liste fiyatı, gerçekleşen fiyat, indirim oranı, kampanya kimliği
- İşlem tipi/iade nedeni
- Resmî tatil, bayram, maaş günü, okul dönemi
- Hava durumu ve mümkünse yaya trafiği
- Online/offline kanal bilgisi

## Model öncesi zorunlu QA eşikleri

- Doğal anahtar tekrarı = 0
- Tarih ayrıştırma hatası = 0
- `TimeId` aralık hatası = 0
- Mağaza-boyut eşleşme çakışmaları açıklanmış
- Her mağaza için gözlem başlangıç/bitiş ve iç boşluk tablosu mevcut
- Negatif ve işaret uyumsuz kayıt politikası yazılı
- Train/validation/test tarihleri sabit ve kronolojik
- Özelliklerin tahmin anında gerçekten mevcut olduğuna ilişkin veri sızıntısı kontrol listesi tamamlanmış

Bu öneriler uygulandıktan sonra temiz panelin beklenen satır sayısı, yalnız mağazanın aktif olduğu günler esas alınırsa mağaza yaşam döngüsüne bağlıdır; bütün {fmt_int(store_time.shape[0])} mağazayı tüm {fmt_int(date_span_days)} günle körlemesine çaprazlamak önerilmez.
"""
    save_text(BASE_DIR / "clean_data_recommendations.md", clean_recommendations)

    print(f"Tamamlandı: {row_count:,} satır, {raw_col_count} ham sütun analiz edildi.")
    print("Raporlar:")
    for name in [
        "data_overview.md",
        "data_quality_report.md",
        "exploratory_analysis.md",
        "forecasting_feasibility_report.md",
        "clean_data_recommendations.md",
    ]:
        print(f"- {BASE_DIR / name}")
    print(f"Grafikler: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
