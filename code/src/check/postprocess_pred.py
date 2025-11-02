import os
import json
import numpy as np
import pandas as pd
import xarray as xr

# ================= 配置区域 =================

# 预测输入 / 输出
PRED_FILES = {
    24: "results/V6/patchtst_h24_pred.csv",
    48: "results/V6/patchtst_h48_pred.csv",
}
OUTPUT_FILES = {
    24: "results/V6/patchtst_h24_pred_post.csv",
    48: "results/V6/patchtst_h48_pred_post.csv",
}

# 评估用 test nc（可选）
TEST_NC = {
    24: "data/test_24h.nc",
    48: "data/test_48h.nc",
}
TRUTH_VAR = "out"

# 训练统计
TRAIN_STATS_JSON = "data/train_cleaned_small_stats.json"

# 是否使用 test 真值估计统计（固定 False，本设计不使用）
USE_TEST_TRUTH_FOR_STATS = False

# 离线评估（如果 True，会计算各阶段 per-county mean RMSE）
EVAL_WITH_TEST_TRUTH = True

# 使用按县平均非零率 还是 全局非零率 来设定基础目标
USE_MEAN_LOC_NZ_RATIO = True

# gating quantile 安全边界
MIN_Q = 0.01
MAX_Q = 0.99

# 原尾部缩放 (p95 比例法) 可与 CDF 匹配互斥
ALPHA_MIN = 0.6
ALPHA_MAX = 1.2
ENABLE_TAIL_SCALE = True   # 若启用 CDF_TAIL_MATCH，会自动忽略此项

ROUND_RESULT = True

# 每个县 max 放大
COUNTY_MAX_EXPAND = 1.10
GLOBAL_CLIP_MAX_QUANTILE = 0.98
GLOBAL_CLIP_EXPAND = 1.05

# ========= 新增 Level 0 功能相关配置 =========

# 1. 分阶段 RMSE 日志（raw / gated / gated_clip / final）
ENABLE_STAGE_RMSE_LOG = True

# 2. Per-location 自适应 gating
ENABLE_PER_LOC_ADAPTIVE_GATING = True
GAMMA = 1.0
AUTO_TUNE_GAMMA = False
GAMMA_CANDIDATES = [0.6, 0.8, 1.0, 1.2, 1.4]

# 3. CDF 尾部分布匹配（与 ENABLE_TAIL_SCALE 互斥）
CDF_TAIL_MATCH = True
CDF_TAIL_QS = [80, 90, 95, 97.5, 99]
CDF_SKIP_IF_CLOSE = True       # 若分布已接近则跳过
CDF_CLOSE_TOL = 0.05           # 5% 以内差异视为接近
CDF_SCOPE = "global"           # 预留扩展：'per_location'

# 4. 动态非零率调节（节日 / 滚动）
DYNAMIC_NZ_ADJUST = True
DYNAMIC_NZ_MODE = "calendar"   # "calendar" | "rolling" | "both"
CALENDAR_UPLIFT = {            # 日期格式 mm-dd
    "12-24": 0.05,
    "12-25": 0.08
}
NZ_MULTIPLIER_CAP = 0.95       # 动态调整后上限

ROLLING_WINDOW_DAYS = 14       # 示例（当前实现未真正扫描，只占位说明）
ROLLING_THRESHOLD_RATIO = 1.30
ROLLING_UPLIFT = 0.05

# =================================================
# 工具函数
# =================================================

def load_train_stats(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"训练统计不存在: {path}")
    with open(path, "r") as f:
        stats = json.load(f)
    if "per_location" not in stats or "global" not in stats:
        raise ValueError("训练统计 JSON 结构不符合预期，需要包含 per_location 和 global")
    return stats

def safe_percentile(arr, q):
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, q))

# 评估相关
def load_truth_long(nc_path, var_name):
    ds = xr.open_dataset(nc_path)
    try:
        da = ds[var_name]
        if da.dims != ("location", "timestamp"):
            da = da.transpose("location", "timestamp")
        df = da.to_dataframe(name="truth").reset_index()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["location"] = df["location"].astype(str)
        return df
    finally:
        ds.close()

def per_county_mean_rmse(df_pred_post: pd.DataFrame, df_truth_long: pd.DataFrame):
    merged = pd.merge(df_pred_post, df_truth_long, on=["timestamp","location"], how="inner")
    if merged.empty:
        return np.nan
    def rmse(a, b): return np.sqrt(np.mean((a - b) ** 2))
    rmses = merged.groupby("location").apply(
        lambda g: rmse(g["truth"].values, g["pred"].values)
    ).values
    if rmses.size == 0:
        return np.nan
    return float(rmses.mean())

# =================================================
# 动态非零率调整
# =================================================
def adjust_target_nz_ratio(base_ratio, timestamps, train_stats):
    if not DYNAMIC_NZ_ADJUST or timestamps is None or len(timestamps) == 0:
        return base_ratio, {"mode": None, "delta": 0.0, "reason": "disabled"}

    ratio = base_ratio
    reasons = []
    ts_series = pd.Series(timestamps).sort_values()

    # 日历 uplift
    if DYNAMIC_NZ_MODE in ("calendar", "both"):
        days = ts_series.dt.strftime("%m-%d").unique()
        delta_sum = 0.0
        for d in days:
            if d in CALENDAR_UPLIFT:
                delta_sum += CALENDAR_UPLIFT[d]
        if delta_sum > 0:
            ratio *= (1 + delta_sum)
            reasons.append(f"calendar(+{delta_sum:.3f})")

    # 滚动 uplift (当前用 train 全局 nz_ratio 占位，可扩展为近期真实统计)
    if DYNAMIC_NZ_MODE in ("rolling", "both"):
        recent_nz = train_stats["global"]["nz_ratio"]
        base_train = train_stats["global"]["nz_ratio"]
        if base_train > 0 and (recent_nz / base_train) > ROLLING_THRESHOLD_RATIO:
            ratio *= (1 + ROLLING_UPLIFT)
            reasons.append(f"rolling(+{ROLLING_UPLIFT:.3f})")

    # 上限限制
    ratio = min(ratio, NZ_MULTIPLIER_CAP)

    return ratio, {
        "mode": DYNAMIC_NZ_MODE,
        "delta": ratio - base_ratio,
        "reason": ";".join(reasons) if reasons else "no_trigger"
    }

# =================================================
# Per-location 自适应 gating
# =================================================
def apply_adaptive_gating(pred_df, train_stats, target_nz_ratio):
    preds = pred_df["pred"].values.astype(float)
    preds[preds < 0] = 0.0
    per_loc_stats = train_stats["per_location"]

    if not ENABLE_PER_LOC_ADAPTIVE_GATING:
        gq = 1 - target_nz_ratio
        gq = min(max(gq, MIN_Q), MAX_Q)
        thr = float(np.quantile(preds, gq))
        gated = preds.copy()
        gated[gated < thr] = 0.0
        return gated, {
            "mode": "global",
            "global_quantile": gq,
            "global_threshold": thr,
            "achieved_nz_ratio": float((gated > 0).mean()),
            "gamma": None
        }

    # 自适应按 location
    loc_groups = pred_df.groupby("location")

    def compute_for_gamma(gamma):
        out = np.zeros_like(preds)
        nz_cnt = 0
        total = 0
        offset = 0
        # 避免 groupby 迭代重排索引，使用 enumerate
        for loc, g in loc_groups:
            g_vals = g["pred"].values.astype(float)
            g_vals[g_vals < 0] = 0.0
            nz_loc = per_loc_stats.get(loc, {}).get("nz_ratio", target_nz_ratio)
            eff_ratio = nz_loc ** gamma
            eff_ratio = min(max(eff_ratio, MIN_Q), MAX_Q)
            gq_loc = 1 - eff_ratio
            thr_loc = np.quantile(g_vals, gq_loc)
            mask = g_vals >= thr_loc
            g_out = g_vals.copy()
            g_out[~mask] = 0.0
            out[offset:offset+len(g_out)] = g_out
            nz_cnt += (g_out > 0).sum()
            total += len(g_out)
            offset += len(g_out)
        return out, (nz_cnt / max(1, total))

    if AUTO_TUNE_GAMMA:
        best_gamma = None
        best_diff = 1e9
        best_gated = None
        for g_c in GAMMA_CANDIDATES:
            gated_try, nz_ratio_after = compute_for_gamma(g_c)
            diff = abs(nz_ratio_after - target_nz_ratio)
            if diff < best_diff:
                best_diff = diff
                best_gamma = g_c
                best_gated = gated_try
        final_gated = best_gated
        final_nz = (final_gated > 0).mean()
        gamma_used = best_gamma
    else:
        final_gated, final_nz = compute_for_gamma(GAMMA)
        gamma_used = GAMMA

    return final_gated, {
        "mode": "adaptive",
        "gamma": gamma_used,
        "target_nz_ratio": target_nz_ratio,
        "achieved_nz_ratio": float(final_nz)
    }

# =================================================
# CDF 尾部匹配
# =================================================
def piecewise_cdf_match(values, train_quantiles_dict, qs=CDF_TAIL_QS):
    v = values.copy()
    mask = v > 0
    v_pos = v[mask]
    if v_pos.size < 10:
        return v, {"applied": False, "reason": "too_few_positive"}

    pred_q = []
    train_q = []
    for q in qs:
        k = str(q)
        if k not in train_quantiles_dict:
            return v, {"applied": False, "reason": f"train_missing_q{k}"}
        train_q.append(train_quantiles_dict[k])
        pred_q.append(np.percentile(v_pos, q))
    pred_q = np.array(pred_q, dtype=float)
    train_q = np.array(train_q, dtype=float)

    # 跳过条件
    if CDF_SKIP_IF_CLOSE:
        # 以最后一个锚点或 95 做参考
        ref_idx = qs.index(95) if 95 in qs else len(qs) - 1
        p_ref, t_ref = pred_q[ref_idx], train_q[ref_idx]
        if t_ref > 0 and abs(p_ref - t_ref) / t_ref < CDF_CLOSE_TOL:
            return v, {"applied": False, "reason": "close_enough"}

    if not np.all(np.diff(pred_q) > 0):
        return v, {"applied": False, "reason": "pred_q_non_monotonic"}

    def seg_map(x):
        if x <= pred_q[0]:
            return x
        if x >= pred_q[-1]:
            slope = (train_q[-1] - train_q[-2]) / max(1e-9, (pred_q[-1] - pred_q[-2]))
            return train_q[-1] + slope * (x - pred_q[-1])
        idx = np.searchsorted(pred_q, x) - 1
        if idx < 0: idx = 0
        x0, x1 = pred_q[idx], pred_q[idx+1]
        y0, y1 = train_q[idx], train_q[idx+1]
        if (x1 - x0) < 1e-9:
            return y0
        a = (x - x0) / (x1 - x0)
        return y0 + a * (y1 - y0)

    mapped = np.array([seg_map(x) for x in v_pos])
    v_new = v
    v_new[mask] = mapped
    return v_new, {
        "applied": True,
        "qs": qs,
        "pred_q": pred_q.tolist(),
        "train_q": train_q.tolist()
    }

# =================================================
# 分阶段 RMSE 计算
# =================================================
def compute_stage_rmses(stage_outputs, truth_df, base_df):
    rmses = {}
    for key, arr in stage_outputs.items():
        tmp = base_df.copy()
        tmp["pred"] = arr
        rmses[key] = per_county_mean_rmse(
            tmp[["timestamp","location","pred"]], truth_df
        )
    return rmses

# =================================================
# 综合后处理 Pipeline
# =================================================
def postprocess_pipeline(pred_df: pd.DataFrame, train_stats: dict):
    per_loc_stats = train_stats["per_location"]
    global_stats = train_stats["global"]

    # 1. 基础目标非零率
    if USE_MEAN_LOC_NZ_RATIO and "mean_loc_nz_ratio" in global_stats:
        base_ratio = global_stats["mean_loc_nz_ratio"]
    else:
        base_ratio = global_stats["nz_ratio"]
    base_ratio = float(min(max(base_ratio, MIN_Q), MAX_Q))

    # 2. 动态调整
    adj_ratio, adj_info = adjust_target_nz_ratio(base_ratio, pred_df["timestamp"], train_stats)

    # 3. gating（全局 或 自适应）
    preds_raw = pred_df["pred"].values.astype(float)
    preds_raw[preds_raw < 0] = 0.0
    gated, gating_info = apply_adaptive_gating(pred_df, train_stats, adj_ratio)
    stage_raw = preds_raw
    stage_gated = gated

    # 4. clip（county / global）
    county_max_map = {loc: per_loc_stats[loc]["max"] for loc in per_loc_stats}
    county_max_arr = np.array(list(county_max_map.values()))
    global_clip = safe_percentile(county_max_arr, GLOBAL_CLIP_MAX_QUANTILE) * GLOBAL_CLIP_EXPAND
    if not np.isfinite(global_clip) or global_clip <= 0:
        global_clip = max(1.0, county_max_arr.max() if county_max_arr.size else 1.0)

    def ub_for_loc(loc):
        cm = county_max_map.get(loc, global_clip)
        return min(global_clip, cm * COUNTY_MAX_EXPAND)

    clip_ub = pred_df["location"].map(ub_for_loc).values
    stage_gated_clip = np.minimum(stage_gated, clip_ub)

    # 5. 尾部处理：CDF 或 旧 tail scaling
    if CDF_TAIL_MATCH:
        train_q_dict = global_stats.get("quantiles", {})
        if not train_q_dict:
            cdf_vals = stage_gated_clip.copy()
            cdf_info = {"applied": False, "reason": "missing_train_quantiles"}
        else:
            cdf_vals, cdf_info = piecewise_cdf_match(stage_gated_clip, train_q_dict, CDF_TAIL_QS)
        final_vals = np.minimum(cdf_vals, clip_ub)
        tail_mode = "cdf"
        alpha_tail = None
    else:
        if ENABLE_TAIL_SCALE:
            train_p95 = global_stats.get("p95", None)
            if train_p95 and train_p95 > 0:
                pred_p95 = safe_percentile(stage_gated_clip, 95)
                if pred_p95 > 1e-9:
                    alpha = train_p95 / pred_p95
                    alpha = min(ALPHA_MAX, max(ALPHA_MIN, alpha))
                    scaled = stage_gated_clip * alpha
                    scaled = np.minimum(scaled, clip_ub)
                else:
                    alpha = 1.0
                    scaled = stage_gated_clip
            else:
                alpha = 1.0
                scaled = stage_gated_clip
        else:
            alpha = 1.0
            scaled = stage_gated_clip
        final_vals = scaled
        cdf_info = None
        alpha_tail = float(alpha)
        tail_mode = "alpha"

    if ROUND_RESULT:
        final_vals = np.round(final_vals).astype(int)

    stage_outputs = {
        "raw": stage_raw,
        "gated": stage_gated,
        "gated_clip": stage_gated_clip,
        "final": final_vals
    }

    info = {
        "adj_info": adj_info,
        "gating_info": gating_info,
        "global_clip": float(global_clip),
        "tail_mode": tail_mode,
        "alpha_tail": alpha_tail,
        "cdf_info": cdf_info
    }
    return final_vals, info, stage_outputs

# =================================================
# 运行入口（单 horizon）
# =================================================
def run_one(h, pred_path, out_path, train_stats):
    print(f"\n==== Horizon {h} : {pred_path} -> {out_path} ====")
    if not os.path.exists(pred_path):
        print(f"[WARN] 预测文件不存在: {pred_path}")
        return None

    df_pred = pd.read_csv(pred_path)
    cols_lower = {c.lower(): c for c in df_pred.columns}
    rename_map = {}
    for need in ["timestamp","location","pred"]:
        if need not in df_pred.columns and need in cols_lower:
            rename_map[cols_lower[need]] = need
    if rename_map:
        df_pred = df_pred.rename(columns=rename_map)

    required = {"timestamp","location","pred"}
    if not required.issubset(df_pred.columns):
        raise ValueError(f"预测文件缺少列: {required} (当前: {df_pred.columns.tolist()})")

    df_pred["timestamp"] = pd.to_datetime(df_pred["timestamp"])
    df_pred["location"]  = df_pred["location"].astype(str)

    # 评估：raw
    if EVAL_WITH_TEST_TRUTH:
        test_nc_path = TEST_NC.get(h, None)
        if test_nc_path is None or not os.path.exists(test_nc_path):
            raise FileNotFoundError(f"开启评估但未找到 test nc: {test_nc_path}")
        df_truth = load_truth_long(test_nc_path, TRUTH_VAR)
        raw_rmse = per_county_mean_rmse(df_pred[["timestamp","location","pred"]], df_truth)
    else:
        raw_rmse = None
        df_truth = None

    # 新 pipeline
    final_vals, info, stage_outputs = postprocess_pipeline(df_pred, train_stats)

    df_post = df_pred.copy()
    df_post["pred"] = final_vals

    # 评估：post
    if EVAL_WITH_TEST_TRUTH:
        post_rmse = per_county_mean_rmse(df_post[["timestamp","location","pred"]], df_truth)
        abs_gain = raw_rmse - post_rmse if (raw_rmse is not None and post_rmse is not None) else None
        rel_gain = (abs_gain / raw_rmse * 100) if (abs_gain is not None and raw_rmse > 0) else None
    else:
        post_rmse = abs_gain = rel_gain = None

    # 分阶段 RMSE
    if EVAL_WITH_TEST_TRUTH and ENABLE_STAGE_RMSE_LOG:
        stage_rmses = compute_stage_rmses(stage_outputs, df_truth, df_pred[["timestamp","location","pred"]])
    else:
        stage_rmses = None

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_post.to_csv(out_path, index=False)

    print("参数信息:")
    print(f"  tail_mode: {info['tail_mode']}")
    if info['tail_mode'] == "alpha":
        print(f"  alpha_tail: {info['alpha_tail']}")
    else:
        print(f"  cdf_info: {info['cdf_info']}")
    print(f"  gating_mode: {info['gating_info']['mode']}")
    print(f"  gating_gamma: {info['gating_info'].get('gamma')}")
    print(f"  achieved_nz_ratio: {info['gating_info'].get('achieved_nz_ratio')}")
    print(f"  adjusted_target_info: {info['adj_info']}")

    if EVAL_WITH_TEST_TRUTH:
        print("评估 (Per-county mean RMSE):")
        print(f"  Raw  : {raw_rmse:.6f}")
        print(f"  Post : {post_rmse:.6f}")
        if abs_gain is not None:
            print(f"  Gain : {abs_gain:.6f}  ({rel_gain:.2f}% 相对改善)")
        if stage_rmses:
            print("  Stage RMSE:")
            for k, v in stage_rmses.items():
                print(f"    {k}: {v:.6f}")
    else:
        print("评估关闭 (EVAL_WITH_TEST_TRUTH=False)，未计算 RMSE。")

    print(f"[OK] 写出 {out_path}")

    record = {
        "horizon": h,
        "out_csv": out_path,
        "raw_per_county_rmse": raw_rmse,
        "post_per_county_rmse": post_rmse,
        "abs_gain": abs_gain,
        "rel_gain_percent": rel_gain,
        "stage_rmse": stage_rmses,
        **info
    }
    return record

# =================================================
# 主函数
# =================================================
def main():
    if USE_TEST_TRUTH_FOR_STATS:
        raise RuntimeError("请保持 USE_TEST_TRUTH_FOR_STATS=False")

    train_stats = load_train_stats(TRAIN_STATS_JSON)

    metrics = []
    for h in sorted(PRED_FILES.keys()):
        metrics.append(run_one(h, PRED_FILES[h], OUTPUT_FILES[h], train_stats))

    metrics_clean = [m for m in metrics if m]
    log_path = "results/V6/postprocess_train_only_summary.json"
    if metrics_clean:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(metrics_clean, f, indent=2)
        print(f"\n汇总参数写出: {log_path}")

if __name__ == "__main__":
    main()
