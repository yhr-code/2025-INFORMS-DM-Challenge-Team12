import os
import json
import numpy as np
import pandas as pd
import xarray as xr

# ================== 可配置常量 ==================
TRAIN_STATS_JSON = "data/train_cleaned_stats.json"

TRAIN_NC_PATH = "data/train_cleaned.nc"
TR_VAR = "out"

TRAIN_CSV_PATH = None        # 若使用 CSV，填路径并设 TRAIN_NC_PATH=None
CSV_VALUE_COL = "value"

PER_LOCATION_Q = True        # 是否计算每县分位
QS = [80, 90, 95, 97.5, 99]

# 是否额外计算增强指标（可单独关掉）
ENABLE_ENHANCED = True

# 是否生成零比例直方图
PLOT_ZERO_RATIO = True
ZERO_RATIO_PNG = "zero_ratio_hist.png"

# 是否保存累计贡献曲线（前 100 点）
STORE_CUMULATIVE = True

# =================================================

try:
    import matplotlib.pyplot as plt
    _HAVE_PLT = True
except ImportError:
    _HAVE_PLT = False
    PLOT_ZERO_RATIO = False  # 无 matplotlib 自动关闭

# ------------- 基础函数 -------------
def compute_zero_stats(arr):
    arr = np.asarray(arr)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"zero_ratio": 0.0, "zero_count": 0, "n_valid": 0}
    zeros = (finite == 0).sum()
    return {
        "zero_ratio": float(zeros / finite.size),
        "zero_count": int(zeros),
        "n_valid": int(finite.size)
    }

def load_values_from_nc(nc_path, var_name):
    if not os.path.exists(nc_path):
        raise FileNotFoundError(f"未找到 NetCDF: {nc_path}")
    ds = xr.open_dataset(nc_path)
    try:
        if var_name not in ds:
            raise KeyError(f"变量 {var_name} 不在文件中")
        da = ds[var_name]
        if "location" not in da.dims or "timestamp" not in da.dims:
            raise ValueError(f"变量 {var_name} 缺少 location / timestamp 维度")
        if da.dims != ("location", "timestamp"):
            da = da.transpose("location", "timestamp")
        arr = da.values.astype(float)  # shape [L, T]
        loc_ids = da.coords["location"].values
        return arr, loc_ids
    finally:
        ds.close()

def load_values_from_csv(csv_path, value_col):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到 CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    needed = {"location", "timestamp", value_col}
    if not needed.issubset(df.columns):
        raise ValueError(f"CSV 需包含列: {needed}, 当前列: {df.columns.tolist()}")
    # 返回长表 + 直接聚合时使用
    return df, df["location"].unique()

def compute_quantiles(arr, qs):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {str(q): 0.0 for q in qs}
    return {str(q): float(np.percentile(arr, q)) for q in qs}

def gini_coefficient(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    mn = x.min()
    if mn < 0:
        x = x - mn  # 平移使非负
    s = x.sum()
    if s <= 0:
        return 0.0
    sorted_x = np.sort(x)
    n = x.size
    index = np.arange(1, n + 1)
    g = 2.0 * np.sum(index * sorted_x) / (n * s) - (n + 1.0) / n
    return float(g)

def theil_index(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    pos = x[x > 0]
    if pos.size == 0:
        return 0.0
    mean = pos.mean()
    if mean <= 0:
        return 0.0
    ratio = pos / (mean + eps)
    t = (ratio * np.log(ratio + eps)).mean()
    return float(t)

def nonzero_descriptives(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    nz = x[x > 0]
    if nz.size == 0:
        return dict(mean=0.0, median=0.0, q90=0.0, count_nonzero=0)
    return dict(
        mean=float(nz.mean()),
        median=float(np.median(nz)),
        q90=float(np.percentile(nz, 90)),
        count_nonzero=int(nz.size)
    )

def compute_top_k_ratio(x, q95_value):
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    top_count = (finite > q95_value).sum()
    return float(top_count / finite.size)

# ------------- 主逻辑 -------------
def main():
    if not os.path.exists(TRAIN_STATS_JSON):
        raise FileNotFoundError(TRAIN_STATS_JSON)
    with open(TRAIN_STATS_JSON, "r") as f:
        stats = json.load(f)

    if "global" not in stats:
        stats["global"] = {}
    if "per_location" not in stats:
        stats["per_location"] = {}

    # 1. 数据加载（两种来源）
    if TRAIN_NC_PATH and os.path.exists(TRAIN_NC_PATH):
        arr2d, loc_ids = load_values_from_nc(TRAIN_NC_PATH, TR_VAR)  # shape [L, T]
        source = "netcdf"
        per_loc_arrays = {str(loc_ids[i]): arr2d[i].ravel() for i in range(len(loc_ids))}
        all_vals = arr2d.ravel()
    elif TRAIN_CSV_PATH and os.path.exists(TRAIN_CSV_PATH):
        df, loc_ids = load_values_from_csv(TRAIN_CSV_PATH, CSV_VALUE_COL)
        source = "csv"
        per_loc_arrays = {}
        all_list = []
        for loc in loc_ids:
            v = df.loc[df["location"] == loc, CSV_VALUE_COL].values.astype(float)
            per_loc_arrays[str(loc)] = v
            all_list.append(v)
        all_vals = np.concatenate(all_list) if all_list else np.array([], dtype=float)
    else:
        raise RuntimeError("请设置正确的 TRAIN_NC_PATH 或 TRAIN_CSV_PATH，并保证文件存在。")

    # 2. 全局基本统计
    q_global = compute_quantiles(all_vals, QS)
    stats["global"]["quantiles"] = q_global
    stats["global"].update(compute_zero_stats(all_vals))

    # 3. 每县分位与 zero stats
    if PER_LOCATION_Q:
        for loc_key, vals in per_loc_arrays.items():
            stats["per_location"].setdefault(loc_key, {})
            stats["per_location"][loc_key]["quantiles"] = compute_quantiles(vals, QS)
            stats["per_location"][loc_key].update(compute_zero_stats(vals))

    # 4. 增强指标
    if ENABLE_ENHANCED:
        # 4.1 全局 gini / theil
        stats["global"]["gini"] = gini_coefficient(all_vals)
        stats["global"]["theil"] = theil_index(all_vals)

        # 4.2 每县增强
        for loc_key, vals in per_loc_arrays.items():
            loc_entry = stats["per_location"].setdefault(loc_key, {})
            # non_zero_ratio
            if loc_entry["n_valid"] > 0:
                loc_entry["non_zero_ratio"] = 1.0 - loc_entry["zero_ratio"]
            else:
                loc_entry["non_zero_ratio"] = 0.0
            # 非零描述
            nz_desc = nonzero_descriptives(vals)
            loc_entry["nonzero_stats"] = {
                "mean": nz_desc["mean"],
                "median": nz_desc["median"],
                "q90": nz_desc["q90"],
                "count_nonzero": nz_desc["count_nonzero"]
            }
            # tail_ratio
            q_dict = loc_entry["quantiles"]
            q95 = q_dict.get("95", 0.0)
            q99 = q_dict.get("99", 0.0)
            if q95 > 0:
                loc_entry["tail_ratio"] = q99 / (q95 + 1e-9)
            else:
                loc_entry["tail_ratio"] = None if q99 > 0 else 1.0
            # gini / theil
            loc_entry["gini"] = gini_coefficient(vals)
            loc_entry["theil"] = theil_index(vals)
            # top_k_ratio
            loc_entry["top_k_ratio"] = compute_top_k_ratio(vals, q95)

        # 4.3 zero_ratio_distribution（县级）
        zero_ratios = np.array(
            [stats["per_location"][k]["zero_ratio"] for k in per_loc_arrays.keys()],
            dtype=float
        )
        if zero_ratios.size > 0:
            stats["global"]["zero_ratio_distribution"] = {
                "count": int(zero_ratios.size),
                "min": float(zero_ratios.min()),
                "q25": float(np.percentile(zero_ratios, 25)),
                "q50": float(np.percentile(zero_ratios, 50)),
                "q75": float(np.percentile(zero_ratios, 75)),
                "max": float(zero_ratios.max()),
                "mean": float(zero_ratios.mean()),
                "std": float(zero_ratios.std(ddof=0))
            }
        else:
            stats["global"]["zero_ratio_distribution"] = {}

        # 4.4 集中度指标
        nonzero_sum_per_loc = []
        nonzero_count_per_loc = []
        for loc_key, vals in per_loc_arrays.items():
            v = np.asarray(vals, dtype=float)
            v = v[np.isfinite(v)]
            nz = v[v > 0]
            nonzero_sum_per_loc.append((loc_key, nz.sum()))
            nonzero_count_per_loc.append((loc_key, nz.size))

        def top_fraction(pairs, top_percent=0.10):
            if not pairs:
                return 0.0
            arr = np.array([v for _, v in pairs], dtype=float)
            total = arr.sum()
            if total <= 0:
                return 0.0
            n = len(arr)
            k = max(1, int(np.ceil(n * top_percent)))
            arr_sorted = np.sort(arr)[::-1]
            return float(arr_sorted[:k].sum() / total)

        concentration = {}
        concentration["nonzero_sum_top_10pct_ratio"] = top_fraction(nonzero_sum_per_loc, 0.10)
        concentration["nonzero_sum_top_20pct_ratio"] = top_fraction(nonzero_sum_per_loc, 0.20)
        concentration["nonzero_count_top_10pct_ratio"] = top_fraction(nonzero_count_per_loc, 0.10)
        concentration["nonzero_count_top_20pct_ratio"] = top_fraction(nonzero_count_per_loc, 0.20)
        concentration["approx_pareto_80_20_sum"] = (
            concentration["nonzero_sum_top_20pct_ratio"] >= 0.80
        )
        concentration["approx_pareto_80_20_count"] = (
            concentration["nonzero_count_top_20pct_ratio"] >= 0.80
        )

        if STORE_CUMULATIVE:
            arr_sum = np.array([v for _, v in nonzero_sum_per_loc], dtype=float)
            total_sum = arr_sum.sum()
            if total_sum > 0:
                arr_sorted = np.sort(arr_sum)[::-1]
                cum = np.cumsum(arr_sorted) / total_sum
                max_points = min(len(cum), 100)
                concentration["sorted_nonzero_sum_fraction"] = [float(c) for c in cum[:max_points]]
            else:
                concentration["sorted_nonzero_sum_fraction"] = []

        stats["global"]["concentration"] = concentration

        # 4.5 可视化：零比例直方图
        if PLOT_ZERO_RATIO and zero_ratios.size > 0 and _HAVE_PLT:
            import seaborn as sns  # 若未安装，可去掉本行 & 改用 plt.hist
            plt.figure(figsize=(6, 4))
            try:
                sns.histplot(zero_ratios, kde=True, bins=30, color="#1f77b4")
            except Exception:
                plt.hist(zero_ratios, bins=30, color="#1f77b4", edgecolor="black", alpha=0.75)
            plt.title("Zero Ratio Distribution (Per Location)")
            plt.xlabel("zero_ratio")
            plt.ylabel("count")
            plt.tight_layout()
            plt.savefig(ZERO_RATIO_PNG, dpi=150)
            plt.close()
            print(f"[图] 零比例直方图已保存 -> {ZERO_RATIO_PNG}")

    # 5. 备份一次（若还没有 .bak）
    bak_path = TRAIN_STATS_JSON + ".bak"
    if not os.path.exists(bak_path):
        with open(bak_path, "w") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

    # 6. 保存
    with open(TRAIN_STATS_JSON, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # 7. 输出概要
    print("=== 统计写入完成 ===")
    print("来源:", source)
    print("全局 quantiles:", q_global)
    print("全局 zero_ratio:", stats["global"]["zero_ratio"],
          "zero_count:", stats["global"]["zero_count"],
          "n_valid:", stats["global"]["n_valid"])
    if ENABLE_ENHANCED:
        print("全局 gini:", stats["global"].get("gini"),
              "theil:", stats["global"].get("theil"))
        conc = stats["global"].get("concentration", {})
        if conc:
            print("非零值前10%县贡献(总和):",
                  f"{conc['nonzero_sum_top_10pct_ratio']:.4f}",
                  "前20%:",
                  f"{conc['nonzero_sum_top_20pct_ratio']:.4f}",
                  "≈80/20?", conc["approx_pareto_80_20_sum"])
    if PER_LOCATION_Q and stats["per_location"]:
        any_loc = next(iter(stats["per_location"]))
        pl = stats["per_location"][any_loc]
        print("示例县:", any_loc)
        print("  quantiles:", pl["quantiles"])
        print("  zero_ratio:", pl["zero_ratio"], "n_valid:", pl["n_valid"])
        if ENABLE_ENHANCED:
            print("  non_zero_ratio:", pl["non_zero_ratio"],
                  "tail_ratio:", pl["tail_ratio"])
            print("  gini:", pl["gini"], "theil:", pl["theil"],
                  "top_k_ratio:", pl["top_k_ratio"])
            print("  nonzero_stats:", pl["nonzero_stats"])

if __name__ == "__main__":
    main()
