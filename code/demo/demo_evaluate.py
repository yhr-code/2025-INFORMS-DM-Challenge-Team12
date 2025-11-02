# demo_evaluate_per_county.py
# Computes RMSE per county, then averages the RMSEs across counties.
# Also computes the RMSE for an all-zero prediction baseline.
# Expects per-county predictions (long format): ["timestamp","location","pred"].

import os
import numpy as np
import pandas as pd
import xarray as xr

SPLIT_DIR = "data/"
PRED_DIR  = "results_new/"

PRED_24 = os.path.join("results/sarimax_enhanced_1/sarimax_enhanced_simplified_pred_24h.csv")  # change if your per-county filename differs
PRED_48 = os.path.join("results/sarimax_enhanced_1/sarimax_enhanced_simplified_pred_48h.csv")  # change if your per-county filename differs

__all__ = [
    "rmse",
    "load_truth_wide",
    "load_pred_long",
    "long_to_wide",
    "per_county_rmse_mean",
    "zero_baseline_rmse"
]

def rmse(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.sqrt(np.mean((y - p) ** 2)))

def load_truth_wide(nc_path: str) -> pd.DataFrame:
    """Return wide df with columns: timestamp, <loc1>, <loc2>, ..."""
    if not os.path.exists(nc_path):
        raise FileNotFoundError(nc_path)
    ds = xr.open_dataset(nc_path)
    try:
        y = ds["out"].transpose("timestamp", "location").values.astype(float)  # (T, L)
        ts = pd.to_datetime(ds["timestamp"].values)
        locs = list(map(str, ds["location"].values))
    finally:
        ds.close()
    df = pd.DataFrame(y, columns=locs, index=ts).reset_index().rename(columns={"index": "timestamp"})
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df

def load_pred_long(csv_path: str) -> pd.DataFrame:
    """Load per-county predictions in long format."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df.columns = [c.strip().lower() for c in df.columns]
    req = {"timestamp", "location", "pred"}
    if not req.issubset(df.columns):
        raise ValueError(f"Prediction file must have columns {req}, got {list(df.columns)}")
    df["location"] = df["location"].astype(str)
    df = df[df["location"] != "STATE_AGG"].copy()
    df = df.drop_duplicates(subset=["timestamp", "location"]).sort_values(["timestamp", "location"]).reset_index(drop=True)
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce").fillna(0.0)
    return df[["timestamp", "location", "pred"]]

def long_to_wide(df_long: pd.DataFrame, locs: list[str]) -> pd.DataFrame:
    """Pivot to wide; ensure all counties present as columns; fill missing preds with 0."""
    if df_long.empty:
        return pd.DataFrame(columns=["timestamp", *locs])
    pivot = df_long.pivot_table(
        index="timestamp", columns="location", values="pred", aggfunc="sum", fill_value=0.0
    )
    pivot = pivot.reindex(columns=locs, fill_value=0.0)
    pivot = pivot.sort_index().reset_index()
    pivot.columns.name = None
    return pivot

def norm_fips(x):
    if pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return f"{x:05d}"
    if isinstance(x, float):
        return f"{int(x):05d}"
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(5)

def per_county_rmse_mean(df_truth_wide, df_pred_long):

    # 复制避免副作用
    dt = df_truth_wide.copy()
    dt.columns = ["timestamp" if c == "timestamp" else norm_fips(c) for c in dt.columns]

    dp = df_pred_long.copy()
    if not {"timestamp","location","pred"} <= set(dp.columns):
        raise ValueError("df_pred_long 需要包含列: timestamp, location, pred")
    dp["location"] = dp["location"].apply(norm_fips)

    # 透视成长 -> 宽
    wide_pred = dp.pivot(index="timestamp", columns="location", values="pred")

    # 对齐时间（如果预测少某些时间戳用 NaN）
    if "timestamp" not in dt.columns:
        raise ValueError("truth 宽表需含 timestamp 列")
    wide_pred = wide_pred.reindex(dt["timestamp"])

    truth_locs = [c for c in dt.columns if c != "timestamp"]
    pred_locs  = list(wide_pred.columns)

    common = sorted(set(truth_locs) & set(pred_locs))
    if not common:
        raise ValueError(f"没有交集县: truth={len(truth_locs)} pred={len(pred_locs)}")

    missing_in_pred = sorted(set(truth_locs) - set(pred_locs))
    if missing_in_pred:
        print(f"[per_county_rmse_mean] 预测缺少 {len(missing_in_pred)} 个县，示例: {missing_in_pred[:10]}")

    rmses = []
    for loc in common:
        yt = dt[loc].values
        yp = wide_pred[loc].values
        mask = ~np.isnan(yt)
        if mask.any():
            diff = yp[mask] - yt[mask]
            rmses.append(np.sqrt(np.mean(diff**2)))

    return float(np.mean(rmses)) if rmses else float("nan")


def zero_baseline_rmse(df_truth_wide: pd.DataFrame) -> float:
    locs = [c for c in df_truth_wide.columns if c != "timestamp"]
    if not locs:
        return float("nan")
    rmses = []
    for loc in locs:
        y = df_truth_wide[loc].values
        p = np.zeros_like(y, dtype=float)
        rmses.append(rmse(y, p))
    return float(np.mean(rmses))

def main():
    t24 = os.path.join(SPLIT_DIR, "test_24h_demo.nc")
    t48 = os.path.join(SPLIT_DIR, "test_48h_demo.nc")
    if not os.path.exists(t24):
        t24 = os.path.join(SPLIT_DIR, "test_24h.nc")
    if not os.path.exists(t48):
        t48 = os.path.join(SPLIT_DIR, "test_48h.nc")

    df_t24 = load_truth_wide(t24)
    df_t48 = load_truth_wide(t48)

    df_p24 = load_pred_long(PRED_24)
    df_p48 = load_pred_long(PRED_48)

    print("==== DEBUG LOCS 24 ====")
    print("Truth columns count (with timestamp):", len(df_t24.columns))
    truth_locs = [c for c in df_t24.columns if c != "timestamp"]
    print("First 15 truth locs:", truth_locs[:15])

    print("Pred rows:", df_p24.shape)
    print(df_p24.head())

    r24 = per_county_rmse_mean(df_t24, df_p24)
    r48 = per_county_rmse_mean(df_t48, df_p48)
    r_avg = np.nanmean([r24, r48])

    z24 = zero_baseline_rmse(df_t24)
    z48 = zero_baseline_rmse(df_t48)
    z_avg = np.nanmean([z24, z48])

    print("Per-county-first RMSE (mean across counties):")
    print(f"  24h: {r24:.4f} (zero baseline: {z24:.4f})")
    print(f"  48h: {r48:.4f} (zero baseline: {z48:.4f})")
    print(f"  Avg: {r_avg:.4f} (zero baseline: {z_avg:.4f})")

if __name__ == "__main__":
    main()
