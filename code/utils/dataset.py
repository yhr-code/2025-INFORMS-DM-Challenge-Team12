import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd

from typing import List, Tuple, Optional, Sequence, Dict, Any



def build_time_encoding(
    timestamps: Sequence,
    config: Optional[Dict[str, Any]] = None,
    return_dataframe: bool = False,
    timezone: Optional[str] = None,
    extend_linear_trend_offset: int = 0
    ) -> Tuple[np.ndarray, List[str]]:
    """
    高级时间特征生成（兼容旧简化风格）。
    参数
    ----
    timestamps : 可转换为 DatetimeIndex 的序列
    config : dict
    支持两类：
    A) 旧版（你现有 build_time_encoding 的参数风格）:
    {
    "use_basic": True,
    "add_binary_flags": True,
    "add_trend": True,
    "seasonalities":[{"name":"day","period":24,"fourier_order":3},...],
    "add_year_fraction": False,
    "add_hour_bucket": False,
    "holidays": [...]
    }
    B) 新版（之前我给你的 time_feature_config）:
    {
    "use_basic": True,
    "add_binary_flags": True,
    "add_trend": True,
    "seasonalities": [
    {"name":"day","period":24,"fourier_order":3},
    {"name":"week","period":247,"fourier_order":2}
    ],
    "add_year_fraction": False,
    "add_hour_bucket": True,
    "holidays": [...],
    "extra_options": {
    "hour_buckets": [(0,5,"late_night"), ...],
    "add_week_of_month": True,
    "add_day_type": True,
    "add_friday_afternoon": True,
    "add_monday_morning": True,
    "add_holiday_distance": True,
    "max_holiday_distance": 8,
    "add_business_day": True
    },
    "dtype": np.float32
    }
    return_dataframe : 是否返回 DataFrame
    timezone : 指定时区（若 timestamps 无 tz）。None 则不强制。
    extend_linear_trend_offset : 当你在“未来时间点”构造特征时，需要让 linear_trend 接续历史，
    传入=历史长度-1（或历史最后 index），函数内部 + 本段索引 / (历史最后 + 当前段长度) 归一。

    复制
    返回
    ----
    enc: np.ndarray 或 DataFrame
    cols: List[str]

    说明
    ----
    - 保持列顺序稳定：基础 -> 二值 -> bucket -> week_of_month -> day_type -> 特殊时段 -> 假期距离 -> 交互 -> trend -> 年度进度 -> seasonalities
    - 如果未来 timestamps 含有尚未出现在 holiday 列表中的节日，不会自动标 1（需要提前配置）。
    - extend_linear_trend_offset 用于预测阶段延长 trend。
    """

    if config is None:
        config = {}
    # 兼容旧命名
    use_basic = config.get("use_basic", True)
    add_binary_flags = config.get("add_binary_flags", True)
    add_trend = config.get("add_trend", True)
    seasonalities = config.get("seasonalities", None)
    add_year_fraction = config.get("add_year_fraction", False)
    add_hour_bucket_flag = config.get("add_hour_bucket", False)
    holidays = config.get("holidays", None)
    dtype = config.get("dtype", np.float32)
    extra = config.get("extra_options", {}) or {}

    # DatetimeIndex
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if timezone:
        if ts.tz is None:
            ts = ts.tz_localize(timezone)
        else:
            ts = ts.tz_convert(timezone)

    df = pd.DataFrame(index=ts)

    # =============== 基础字段 ===============
    df["hour"] = ts.hour
    df["dow"] = ts.dayofweek
    df["day"] = ts.day
    df["month"] = ts.month
    df["day_of_year"] = ts.dayofyear
    df["year"] = ts.year

    feats = []
    cols = []

    def add_array(name, arr):
        feats.append(np.asarray(arr, dtype=dtype))
        cols.append(name)

    def add_cycle(base_vals, period, prefix):
        ang = 2 * np.pi * base_vals / period
        add_array(f"{prefix}_sin", np.sin(ang))
        add_array(f"{prefix}_cos", np.cos(ang))

    # =============== 1. 基础循环 sin/cos ===============
    if use_basic:
        add_cycle(df["hour"].values, 24, "hour")
        add_cycle(df["dow"].values, 7, "dow")
        # month: 0-11
        add_cycle(df["month"].values - 1, 12, "month")
        # day_of_year: 0-based
        doy0 = df["day_of_year"].values - 1
        doy_period = 366 if ts.is_leap_year.any() else 365
        add_cycle(doy0, doy_period, "doy")

    # =============== 2. 二值标记 ===============
    if add_binary_flags:
        add_array("is_weekend", (df["dow"].values >= 5).astype(dtype))
        add_array("month_start", ts.is_month_start.astype(dtype))
        add_array("month_end", ts.is_month_end.astype(dtype))
        add_array("quarter_start", ts.is_quarter_start.astype(dtype))
        add_array("quarter_end", ts.is_quarter_end.astype(dtype))

    # is_holiday / business_day
    holiday_set = set()
    if holidays:
        holiday_set = {pd.to_datetime(h).date() for h in holidays}
    is_holiday = np.array([int(d.date() in holiday_set) for d in ts], dtype=dtype)
    if holidays is not None:
        add_array("is_holiday", is_holiday)
    if extra.get("add_business_day", True):
        # 当未生成 is_holiday 列也能工作：直接使用上方 is_holiday 数组
        is_weekend = (df["dow"].values >= 5).astype(int)
        is_business_day = ((is_weekend == 0) & (is_holiday == 0)).astype(dtype)
        add_array("is_business_day", is_business_day)

    # =============== 3. Hour Buckets（高级自定义或旧简单版） ===============
    # 优先使用 extra_options.hour_buckets
    hour_buckets = extra.get("hour_buckets", None)
    if hour_buckets:
        h = df["hour"].values
        for (start, end, name) in hour_buckets:
            mask = ((h >= start) & (h < end)).astype(dtype)
            add_array(f"hour_bucket_{name}", mask)
    elif add_hour_bucket_flag:
        # 兼容旧函数的固定分桶
        h = df["hour"].values
        bucket = np.zeros_like(h)
        bucket[(h >= 6) & (h <= 9)] = 1
        bucket[(h >= 10) & (h <= 16)] = 2
        bucket[(h >= 17) & (h <= 20)] = 3
        bucket[(h >= 21) | (h <= 5)] = 4
        for b in range(5):
            add_array(f"hour_bucket_{b}", (bucket == b).astype(dtype))

    # =============== 4. week_of_month ===============
    if extra.get("add_week_of_month", False):
        wom = ((df["day"].values - 1)//7 + 1)
        for v in np.unique(wom):
            add_array(f"week_of_month_{v}", (wom == v).astype(dtype))

    # =============== 5. day_type (0 business /1 weekend /2 holiday) ===============
    if extra.get("add_day_type", False):
        dow = df["dow"].values
        dt = np.where(is_holiday == 1, 2, np.where(dow >= 5, 1, 0))
        for v in [0,1,2]:
            add_array(f"day_type_{v}", (dt == v).astype(dtype))

    # =============== 6. 特殊时段标记 ===============
    if extra.get("add_friday_afternoon", False):
        add_array("is_friday_afternoon", ((df["dow"].values == 4) & (df["hour"].values >= 15)).astype(dtype))
    if extra.get("add_monday_morning", False):
        add_array("is_monday_morning", ((df["dow"].values == 0) & (df["hour"].values < 12)).astype(dtype))

    # =============== 7. 假期距离（需 holidays） ===============
    if extra.get("add_holiday_distance", False) and len(holiday_set) > 0:
        hol_sorted = sorted(list(holiday_set))
        from bisect import bisect_left
        days_to_next = []
        days_from_prev = []
        local_dates = ts.date
        for d in local_dates:
            pos = bisect_left(hol_sorted, d)
            if pos < len(hol_sorted):
                days_to_next.append((hol_sorted[pos] - d).days)
            else:
                days_to_next.append(np.nan)
            if pos > 0:
                days_from_prev.append((d - hol_sorted[pos-1]).days)
            else:
                days_from_prev.append(np.nan)
        days_to_next = np.array(days_to_next, dtype=float)
        days_from_prev = np.array(days_from_prev, dtype=float)
        max_cap = extra.get("max_holiday_distance", 8)
        def cap(a):
            a[np.isnan(a)] = max_cap + 1
            a = np.clip(a, -max_cap-1, max_cap+1)
            return a
        dtn = cap(days_to_next)
        dfp = cap(days_from_prev)
        add_array("days_to_next_holiday", dtn)
        add_array("days_from_prev_holiday", dfp)
        add_array("pre_holiday", (dtn == 1).astype(dtype))
        add_array("post_holiday", (dfp == 1).astype(dtype))
        add_array("holiday_window_3d", ((dtn == 1) | (dfp == 1) | (is_holiday == 1)).astype(dtype))

    # =============== 8. 交互特征（示例 hour * is_weekend） ===============
    if extra.get("add_hour_x_is_weekend", True):
        iw = (df["dow"].values >= 5).astype(float)
        add_array("hour_x_is_weekend", df["hour"].values * iw)

    # =============== 9. 趋势 ===============
    if add_trend:
        L = len(ts)
        # extend_linear_trend_offset>0 用于未来扩展
        base_idx = np.arange(L) + extend_linear_trend_offset
        denom = max(1, (extend_linear_trend_offset + L - 1))
        add_array("linear_trend_0_1", base_idx / denom)

    # =============== 10. 年度进度（可选） ===============
    if add_year_fraction:
        year = df["year"].values
        doy0 = df["day_of_year"].values - 1
        # 每个时间点所在年份天数
        leap_flags = pd.Series(ts).dt.is_leap_year.values
        days_in_year = np.where(leap_flags, 366, 365)
        frac = (doy0 + df["hour"].values / 24.0) / days_in_year
        year_fraction = year + frac
        add_array("year_fraction", year_fraction.astype(dtype))

    # =============== 11. 可自定义 Fourier 季节性（补充/叠加） ===============
    if seasonalities:
        # 使用时间步索引，以“原始数据间隔”为时间单位
        t_index = np.arange(len(ts), dtype=float)
        for se in seasonalities:
            name = se.get("name","seas")
            period = float(se["period"])
            order = int(se.get("fourier_order", 1))
            for k in range(1, order+1):
                angle = 2 * np.pi * k * t_index / period
                add_array(f"{name}_fourier_sin_{k}", np.sin(angle))
                add_array(f"{name}_fourier_cos_{k}", np.cos(angle))

    # 组装
    if len(feats) == 0:
        enc = np.zeros((len(ts), 0), dtype=dtype)
    else:
        enc = np.stack(feats, axis=1)

    if return_dataframe:
        return pd.DataFrame(enc, index=ts, columns=cols), cols
    return enc, cols


class OutageForecastDataset(Dataset):
    def __init__(
        self,
        outages: np.ndarray,          # (T,N)
        tracked: np.ndarray,          # (T,N)
        weather: np.ndarray,          # (T,N,Fw)
        timestamps,                   # (T,)
        input_len: int,
        pred_len: int,
        use_outage_as_feature: bool = True,
        add_tracked_as_feature: bool = True,
        time_encoding: Optional[np.ndarray] = None, # (T,4)
        standardize_features: bool = True,
        log1p_outage: bool = True
    ):
        self.outages_raw = outages.astype(np.float32)
        self.tracked_raw = tracked.astype(np.float32)
        self.weather_raw = weather.astype(np.float32)
        self.T, self.N = outages.shape
        self.Fw = weather.shape[2]

        self.input_len = input_len
        self.pred_len = pred_len
        self.use_outage_as_feature = use_outage_as_feature
        self.add_tracked_as_feature = add_tracked_as_feature
        self.time_encoding = time_encoding.astype(np.float32) if time_encoding is not None else None
        self.log1p_outage = log1p_outage

        # Prepare transformed outages for learning
        if log1p_outage:
            self.outages = np.log1p(self.outages_raw)
        else:
            self.outages = self.outages_raw

        # Build feature matrix
        # base: weather
        feature_list = [self.weather_raw]  # (T,N,Fw)
        feature_dims = [self.Fw]

        if self.use_outage_as_feature:
            feature_list.append(self.outages[..., None])  # (T,N,1)
            feature_dims.append(1)
        if self.add_tracked_as_feature:
            feature_list.append(self.tracked_raw[..., None])  # (T,N,1)
            feature_dims.append(1)
        if self.time_encoding is not None:
            # broadcast time encoding to each node
            te = np.repeat(self.time_encoding[:, None, :], self.N, axis=1)  # (T,N,4)
            feature_list.append(te)
            feature_dims.append(self.time_encoding.shape[1])

        self.features = np.concatenate(feature_list, axis=2)  # (T,N,F_total)
        self.F_total = sum(feature_dims)

        # Feature scaling (excluding target transform already done above)
        if standardize_features:
            # compute mean/std over time and nodes
            feat_2d = self.features.reshape(-1, self.F_total)
            self.feat_mean = feat_2d.mean(axis=0, keepdims=True)
            self.feat_std = feat_2d.std(axis=0, keepdims=True) + 1e-6
            self.features = (self.features - self.feat_mean) / self.feat_std
        else:
            self.feat_mean = np.zeros((1, self.F_total), dtype=np.float32)
            self.feat_std = np.ones((1, self.F_total), dtype=np.float32)

        # For output scaling (we already log1p if chosen); to compute inverse later
        self.out_mean = 0.0
        self.out_std = 1.0

        # Indices we can sample
        self.max_start = self.T - (self.input_len + self.pred_len)
        if self.max_start < 0:
            raise ValueError(f"时间长度不足：T={self.T}, 需要至少 {self.input_len + self.pred_len}")
        self.indices = list(range(self.max_start + 1))

        print("[DBG] T=", self.T,
      "input_len=", self.input_len,
      "pred_len=", self.pred_len)

        calc_max_start = self.T - (self.input_len + self.pred_len)
        print("[DBG] calc_max_start=", calc_max_start)

        # 如果你有 self.max_start / self.starts：
        print("[DBG] hasattr max_start:", hasattr(self, "max_start"),
            "self.max_start=", getattr(self, "max_start", None))

        if hasattr(self, "starts"):
            print("[DBG] len(starts)=", len(self.starts),
                "first/last starts:", self.starts[0], self.starts[-1])
            print("[DBG] 是否包含理论最后起点:", calc_max_start in self.starts)


    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        s = self.indices[idx]
        e = s + self.input_len
        p_end = e + self.pred_len

        x = self.features[s:e]              # (input_len, N, F_total)
        y = self.outages[e:p_end]           # (pred_len, N) transformed target
        # For metrics (inverse transform) we also return raw y
        y_raw = self.outages_raw[e:p_end]   # (pred_len, N)

        sample = {
            "x": torch.from_numpy(x),            # (L,N,F)
            "y": torch.from_numpy(y),
            "y_raw": torch.from_numpy(y_raw),
        }
        return sample

class StandardizedSubset(Dataset):
        def __init__(self, base, indices, mean, std):
            self.base = base
            self.indices = indices
            self.mean = mean.view(1,1,1,-1)
            self.std  = std.view(1,1,1,-1)
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, i):
            real_idx = self.indices[i]
            sample = self.base[real_idx]
            x = sample["x"].float()
            x = (x - self.mean) / self.std
            sample["x"] = x
            return sample

def build_dataset_vectorized(
    outages, weather, tracked, timestamps,
    input_len, pred_len,
    use_outage_as_feature=True,
    add_tracked_as_feature=True,
    use_time_encoding=True,
    subsample_zero_ratio=1.0,
    seed=42,
    time_feature_config: Optional[Dict[str, Any]] = None,
    timezone: Optional[str] = None
    ):
    """
    新增参数:
    time_feature_config: 传新版或旧版配置；新版传我之前给你那个 dict 即可。
    timezone: 给时间特征指定时区（可选）。
    其他逻辑与原版保持一致。
    """
    rng = np.random.default_rng(seed)
    T, N = outages.shape
    comps = [weather]


    if use_outage_as_feature:
        comps.append(outages[..., None])
    if add_tracked_as_feature:
        comps.append(tracked[..., None])

    te_cols = []
    te_full = None

    if use_time_encoding:
        if time_feature_config is None:
            time_feature_config = dict(use_basic=True, add_binary_flags=True, add_trend=True)
        te_full, te_cols = build_time_encoding(
                timestamps,
                config=time_feature_config,
                timezone=timezone
            )

        te_rep = np.repeat(te_full[:, None, :], N, axis=1)
        comps.append(te_rep)

    base = np.concatenate(comps, axis=2)  # (T,N,F_total)
    F_total = base.shape[2]

    W = T - (input_len + pred_len) + 1
    if W <= 0:
        raise ValueError(f"T={T} < input_len+pred_len={input_len+pred_len}")

    sw = sliding_window_view(base, window_shape=input_len, axis=0)  # (W',N,F_total,input_len)
    sw = np.moveaxis(sw, -1, 2)   # (W',N,input_len,F_total)
    W_sw = sw.shape[0]
    if W_sw > W:
        sw = sw[:W]

    last = sw[:, :, -1, :]
    mean = sw.mean(axis=2)
    std = sw.std(axis=2)
    minv = sw.min(axis=2)
    maxv = sw.max(axis=2)

    L = sw.shape[2]
    t_local = np.arange(L, dtype=np.float32)
    t_mean = t_local.mean()
    t_c = (t_local - t_mean).reshape(1,1,L,1)
    mean_expanded = mean[:, :, None, :]
    x_center = sw - mean_expanded
    denom = (t_c[...,0]**2).sum() + 1e-8
    slope = (x_center * t_c).sum(axis=2) / denom

    emb_all = np.concatenate([last, mean, std, minv, maxv, slope], axis=2)  # (W,N,6F_total)
    emb_dim = emb_all.shape[-1]

    # 未来标签
    out_index = (np.arange(W)[:, None] + input_len) + np.arange(pred_len)[None, :]
    y_future = outages[out_index]  # (W,pred_len,N)

    # horizon 编码
    steps = np.arange(pred_len, dtype=np.float32)
    step_sin = np.sin(2 * np.pi * steps / pred_len)
    step_cos = np.cos(2 * np.pi * steps / pred_len)
    h_norm = steps / (pred_len - 1.0)
    emb_rep = np.repeat(emb_all[:, :, None, :], pred_len, axis=2)

    step_sin_rep = np.broadcast_to(step_sin[None,None,:,None], (W,N,pred_len,1))
    step_cos_rep = np.broadcast_to(step_cos[None,None,:,None], (W,N,pred_len,1))
    h_norm_rep   = np.broadcast_to(h_norm[None,None,:,None],   (W,N,pred_len,1))

    X_core = np.concatenate([emb_rep, step_sin_rep, step_cos_rep, h_norm_rep], axis=3)

    # 目标时间编码（逐预测步）
    if use_time_encoding:
        # 预测时刻的索引
        w_idx = np.repeat(np.arange(W), N * pred_len)
        h_idx = np.tile(np.arange(pred_len), W * N)
        target_pos = w_idx // (N * pred_len)  # 其实等价于 np.repeat(np.arange(W), N*pred_len)? 已有 w_idx
        # 真实目标全局时间 index:
        # 起点 = window_start + input_len
        # => window_start = np.repeat(np.arange(W), N*pred_len)? 已在 w_idx
        # 重新构造更直观：
        base_window_starts = np.repeat(np.arange(W), N*pred_len)
        target_time_idx = base_window_starts + input_len + h_idx  # (rows,)
        target_time_enc = te_full[target_time_idx]
        target_time_cols = [f"tgt_{c}" for c in te_cols]
    else:
        target_time_enc = np.zeros((W*N*pred_len, 0), dtype=np.float32)
        target_time_cols = []

    rows = W * N * pred_len
    X_flat = X_core.reshape(rows, emb_dim + 3)
    y_flat = y_future.transpose(0,2,1).reshape(rows)

    df = pd.DataFrame(
        X_flat,
        columns=[f"emb_{i}" for i in range(emb_dim)] + ["step_sin", "step_cos", "h_norm"]
    )
    df["y"] = y_flat

    if use_time_encoding:
        for j, col in enumerate(target_time_cols):
            df[col] = target_time_enc[:, j]

    pi_true = (df.y == 0).mean()

    if subsample_zero_ratio < 1.0:
        zero_df = df[df.y == 0]
        pos_df = df[df.y > 0]
        keep_zero = zero_df.sample(frac=subsample_zero_ratio, random_state=seed)
        df = pd.concat([keep_zero, pos_df], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    pi_model = (df.y == 0).mean()

    feature_cols = [c for c in df.columns if c.startswith("emb_")]
    feature_cols += ["step_sin","step_cos","h_norm"]
    feature_cols += target_time_cols

    meta = dict(
        W=W, N=N,
        pred_len=pred_len,
        emb_dim=emb_dim,
        time_cols=te_cols,
        target_time_cols=target_time_cols,
        pi_true=pi_true,
        pi_model=pi_model,
        time_feature_config=time_feature_config
    )
    print(f"[DEBUG] W={W} emb_all={emb_all.shape} rows={rows} "
        f"pi_true={pi_true:.4f} pi_model={pi_model:.4f} time_feats={len(te_cols)}")

    return df, feature_cols, pi_true, pi_model, F_total, meta

def build_dataset_vectorized_test(
    outages, weather, tracked, timestamps,
    input_len, pred_len,
    use_outage_as_feature=True,
    add_tracked_as_feature=True,
    use_time_encoding=True,
    subsample_zero_ratio=1.0,
    seed=42,
    time_feature_config: Optional[Dict[str, Any]] = None,
    timezone: Optional[str] = None
    ):
    """
    新增参数:
    time_feature_config: 传新版或旧版配置；新版传我之前给你那个 dict 即可。
    timezone: 给时间特征指定时区（可选）。
    其他逻辑与原版保持一致。
    """
    rng = np.random.default_rng(seed)

    max_T = 250   # 你想保留的时间长度
    if outages.shape[0] > max_T:
        outages = outages[:max_T]
        weather = weather[:max_T]
        tracked = tracked[:max_T]
        timestamps = timestamps[:max_T]



    T, N = outages.shape
    comps = [weather]
    


    if use_outage_as_feature:
        comps.append(outages[..., None])
    if add_tracked_as_feature:
        comps.append(tracked[..., None])

    te_cols = []
    te_full = None

    if use_time_encoding:
        if time_feature_config is None:
            time_feature_config = dict(use_basic=True, add_binary_flags=True, add_trend=True)
        te_full, te_cols = build_time_encoding(
                timestamps,
                config=time_feature_config,
                timezone=timezone
            )

        te_rep = np.repeat(te_full[:, None, :], N, axis=1)
        comps.append(te_rep)

    base = np.concatenate(comps, axis=2)  # (T,N,F_total)
    F_total = base.shape[2]

    W = T - (input_len + pred_len) + 1
    if W <= 0:
        raise ValueError(f"T={T} < input_len+pred_len={input_len+pred_len}")

    sw = sliding_window_view(base, window_shape=input_len, axis=0)  # (W',N,F_total,input_len)
    sw = np.moveaxis(sw, -1, 2)   # (W',N,input_len,F_total)
    W_sw = sw.shape[0]
    if W_sw > W:
        sw = sw[:W]

    last = sw[:, :, -1, :]
    mean = sw.mean(axis=2)
    std = sw.std(axis=2)
    minv = sw.min(axis=2)
    maxv = sw.max(axis=2)

    L = sw.shape[2]
    t_local = np.arange(L, dtype=np.float32)
    t_mean = t_local.mean()
    t_c = (t_local - t_mean).reshape(1,1,L,1)
    mean_expanded = mean[:, :, None, :]
    x_center = sw - mean_expanded
    denom = (t_c[...,0]**2).sum() + 1e-8
    slope = (x_center * t_c).sum(axis=2) / denom

    emb_all = np.concatenate([last, mean, std, minv, maxv, slope], axis=2)  # (W,N,6F_total)
    emb_dim = emb_all.shape[-1]

    # 未来标签
    out_index = (np.arange(W)[:, None] + input_len) + np.arange(pred_len)[None, :]
    y_future = outages[out_index]  # (W,pred_len,N)

    # horizon 编码
    steps = np.arange(pred_len, dtype=np.float32)
    step_sin = np.sin(2 * np.pi * steps / pred_len)
    step_cos = np.cos(2 * np.pi * steps / pred_len)
    h_norm = steps / (pred_len - 1.0)
    emb_rep = np.repeat(emb_all[:, :, None, :], pred_len, axis=2)

    step_sin_rep = np.broadcast_to(step_sin[None,None,:,None], (W,N,pred_len,1))
    step_cos_rep = np.broadcast_to(step_cos[None,None,:,None], (W,N,pred_len,1))
    h_norm_rep   = np.broadcast_to(h_norm[None,None,:,None],   (W,N,pred_len,1))

    X_core = np.concatenate([emb_rep, step_sin_rep, step_cos_rep, h_norm_rep], axis=3)

    # 目标时间编码（逐预测步）
    if use_time_encoding:
        # 预测时刻的索引
        w_idx = np.repeat(np.arange(W), N * pred_len)
        h_idx = np.tile(np.arange(pred_len), W * N)
        target_pos = w_idx // (N * pred_len)  # 其实等价于 np.repeat(np.arange(W), N*pred_len)? 已有 w_idx
        # 真实目标全局时间 index:
        # 起点 = window_start + input_len
        # => window_start = np.repeat(np.arange(W), N*pred_len)? 已在 w_idx
        # 重新构造更直观：
        base_window_starts = np.repeat(np.arange(W), N*pred_len)
        target_time_idx = base_window_starts + input_len + h_idx  # (rows,)
        target_time_enc = te_full[target_time_idx]
        target_time_cols = [f"tgt_{c}" for c in te_cols]
    else:
        target_time_enc = np.zeros((W*N*pred_len, 0), dtype=np.float32)
        target_time_cols = []

    rows = W * N * pred_len
    X_flat = X_core.reshape(rows, emb_dim + 3)
    y_flat = y_future.transpose(0,2,1).reshape(rows)

    df = pd.DataFrame(
        X_flat,
        columns=[f"emb_{i}" for i in range(emb_dim)] + ["step_sin", "step_cos", "h_norm"]
    )
    df["y"] = y_flat

    if use_time_encoding:
        for j, col in enumerate(target_time_cols):
            df[col] = target_time_enc[:, j]

    pi_true = (df.y == 0).mean()

    if subsample_zero_ratio < 1.0:
        zero_df = df[df.y == 0]
        pos_df = df[df.y > 0]
        keep_zero = zero_df.sample(frac=subsample_zero_ratio, random_state=seed)
        df = pd.concat([keep_zero, pos_df], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    pi_model = (df.y == 0).mean()

    feature_cols = [c for c in df.columns if c.startswith("emb_")]
    feature_cols += ["step_sin","step_cos","h_norm"]
    feature_cols += target_time_cols

    meta = dict(
        W=W, N=N,
        pred_len=pred_len,
        emb_dim=emb_dim,
        time_cols=te_cols,
        target_time_cols=target_time_cols,
        pi_true=pi_true,
        pi_model=pi_model,
        time_feature_config=time_feature_config
    )
    print(f"[DEBUG] W={W} emb_all={emb_all.shape} rows={rows} "
        f"pi_true={pi_true:.4f} pi_model={pi_model:.4f} time_feats={len(te_cols)}")

    return df, feature_cols, pi_true, pi_model, F_total, meta

def _align_time_encoding_columns(
    arr: np.ndarray,
    cols_current: List[str],
    cols_target: List[str]
) -> np.ndarray:
    """
    将时间特征矩阵对齐到目标列集合:
      - 缺失列补 0
      - 多余列丢弃
      - 按目标列顺序重排
    返回对齐后的 numpy 数组 (H, len(cols_target))
    """
    if cols_current == cols_target:
        return arr  # 已经一致

    df = pd.DataFrame(arr, columns=cols_current)

    # 补缺列
    for c in cols_target:
        if c not in df.columns:
            df[c] = 0.0

    # 丢弃多余列
    extra = [c for c in df.columns if c not in cols_target]
    if extra:
        df = df.drop(columns=extra)

    # 重排顺序
    df = df[cols_target]
    return df.values


def prepare_last_window_embedding(
    outages: np.ndarray,
    weather: np.ndarray,
    tracked: np.ndarray,
    timestamps,
    input_len: int,
    pred_len: int,
    use_outage_as_feature: bool = True,
    add_tracked_as_feature: bool = True,
    use_time_encoding: bool = True,
    future_timestamps=None,
    time_feature_config: Optional[Dict[str, Any]] = None,
    timezone: Optional[str] = None,
    extend_linear_trend: bool = True,
    return_meta: bool = False
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    构造推理阶段最后一个窗口的多步预测特征 (N * pred_len 行)，列顺序与训练阶段一致。
    """
    # ---------- 基本校验 ----------
    if future_timestamps is None:
        raise ValueError("future_timestamps 不能为空")
    future_timestamps = pd.to_datetime(future_timestamps)
    timestamps = pd.to_datetime(timestamps)

    T, N = outages.shape
    if input_len > T:
        raise ValueError(f"input_len={input_len} > T={T}")
    if len(future_timestamps) != pred_len:
        raise ValueError(
            f"future_timestamps 长度 {len(future_timestamps)} != pred_len={pred_len}"
        )

    start = T - input_len
    in_slice = slice(start, T)  # 历史窗口

    # ---------- 基础特征拼接 ----------
    comps = [weather[in_slice]]  # (L, N, Fw)

    if use_outage_as_feature:
        comps.append(outages[in_slice][..., None])  # (L, N, 1)

    if add_tracked_as_feature:
        tracked_slice = tracked[in_slice]
        if tracked_slice.ndim == 2:
            tracked_slice = tracked_slice[..., None]
        comps.append(tracked_slice)

    te_cols = []
    if use_time_encoding:
        if time_feature_config is None:
            time_feature_config = dict(use_basic=True, add_binary_flags=True, add_trend=True)

        # 训练阶段是对全历史编码 -> 再截取末尾
        te_full, te_cols = build_time_encoding(
            timestamps,
            config=time_feature_config,
            timezone=timezone
        )
        te_hist = te_full[in_slice]            # (L, C)
        te_rep = np.repeat(te_hist[:, None, :], N, axis=1)  # (L, N, C)
        comps.append(te_rep)

    base = np.concatenate(comps, axis=2)  # (L, N, F_total)
    L = base.shape[0]
    F_total = base.shape[2]

    # ---------- 统计与斜率 ----------
    last = base[-1]                # (N, F_total)
    mean = base.mean(axis=0)
    std = base.std(axis=0)
    minv = base.min(axis=0)
    maxv = base.max(axis=0)

    t_local = np.arange(L, dtype=np.float32)
    t_center = t_local - t_local.mean()
    denom = (t_center ** 2).sum() + 1e-8
    x_center = base - mean[None, :, :]
    slope = (x_center * t_center[:, None, None]).sum(axis=0) / denom  # (N, F_total)

    emb = np.concatenate([last, mean, std, minv, maxv, slope], axis=1)  # (N, 6F_total)
    emb_dim = emb.shape[1]

    # ---------- Horizon 编码 ----------
    steps = np.arange(pred_len, dtype=np.float32)
    step_sin = np.sin(2 * np.pi * steps / pred_len)
    step_cos = np.cos(2 * np.pi * steps / pred_len)
    h_norm = steps / max(1.0, (pred_len - 1.0))

    # ---------- 未来时间编码 ----------
    if use_time_encoding:
        te_future_raw, te_future_cols = build_time_encoding(
            future_timestamps,
            config=time_feature_config,
            timezone=timezone
        )

        # 先对齐列（处理未来缺少 week_of_month_1/2/3 的情况）
        te_future_raw = _align_time_encoding_columns(
            te_future_raw, te_future_cols, te_cols
        )

        # 线性趋势列名可能是 linear_trend_0_1 或其他前缀
        if extend_linear_trend:
            lt_indices = [i for i, c in enumerate(te_cols) if c.startswith("linear_trend")]
            if lt_indices:
                lt_idx = lt_indices[0]
                base_den = max(1, len(timestamps) - 1)
                future_indices = (len(timestamps) - 1) + (np.arange(pred_len) + 1)
                # 延伸：继续按照 (历史最大索引 + k) / (历史长度-1)，会 >1
                te_future_raw[:, lt_idx] = future_indices / base_den

        target_time_enc = te_future_raw  # (H, C)
        target_time_cols = [f"tgt_{c}" for c in te_cols]
    else:
        target_time_enc = np.zeros((pred_len, 0), dtype=np.float32)
        target_time_cols = []

    # ---------- 组合 (向量化) ----------
    emb_rep = np.repeat(emb[:, None, :], pred_len, axis=1)  # (N, H, emb_dim)
    step_sin_rep = step_sin[None, :, None].repeat(N, axis=0)
    step_cos_rep = step_cos[None, :, None].repeat(N, axis=0)
    h_norm_rep = h_norm[None, :, None].repeat(N, axis=0)

    horizon_core = np.concatenate(
        [emb_rep, step_sin_rep, step_cos_rep, h_norm_rep],
        axis=2
    )  # (N, H, emb_dim + 3)

    if use_time_encoding:
        tgt_rep = np.repeat(target_time_enc[None, :, :], N, axis=0)  # (N, H, Ct)
        X = np.concatenate([horizon_core, tgt_rep], axis=2)
    else:
        X = horizon_core

    X_flat = X.reshape(N * pred_len, -1)

    cols = (
        [f"emb_{i}" for i in range(emb_dim)] +
        ["step_sin", "step_cos", "h_norm"] +
        target_time_cols
    )
    df_feat = pd.DataFrame(X_flat, columns=cols)

    if return_meta:
        meta = dict(
            N=N,
            pred_len=pred_len,
            input_len=input_len,
            emb_dim=emb_dim,
            F_total=F_total,
            time_cols=te_cols,
            target_time_cols=target_time_cols,
            extend_linear_trend=extend_linear_trend
        )
        return df_feat, meta

    return df_feat



# ========== 在线滑动窗口缓存（示例） ==========
class LastWindowEmbeddingCache:
    """
    用于在线推理：
      1. 初始化缓存当前最后窗口原始序列 (L,N,F_total)
      2. update(new_out_row, new_weather_row, new_tracked_row, new_timestamp)
      3. 调用 build_features(pred_len, future_timestamps) 拿到与训练一致的特征
    简化策略：每次 update 后仍重新向量化统计（避免 slope 增量复杂度）
    在数据量中等 (N*F_total 不超上万) 时可接受；如需极致性能再做增量公式。
    """
    def __init__(
        self,
        outages, weather, tracked, timestamps,
        input_len,
        use_outage_as_feature=True,
        add_tracked_as_feature=True,
        use_time_encoding=True
    ):
        self.input_len = input_len
        self.use_outage = use_outage_as_feature
        self.add_tracked = add_tracked_as_feature
        self.use_time_encoding = use_time_encoding

        self.timestamps = list(pd.to_datetime(timestamps))
        self.outages_hist = outages[-input_len:].copy()
        self.weather_hist = weather[-input_len:].copy()
        self.tracked_hist = tracked[-input_len:].copy()
        if use_time_encoding:
            self.te_full_all, self.te_cols = build_time_encoding(self.timestamps[-input_len:])
        else:
            self.te_cols = []
            self.te_full_all = np.zeros((input_len, 0))

    def _build_base(self):
        comps = [self.weather_hist]
        if self.use_outage:
            comps.append(self.outages_hist[..., None])
        if self.add_tracked:
            comps.append(self.tracked_hist[..., None])
        if self.use_time_encoding:
            te_hist, _ = build_time_encoding(self.timestamps[-self.input_len:])
            te_rep = np.repeat(te_hist[:, None, :], self.outages_hist.shape[1], axis=1)
            comps.append(te_rep)
        base = np.concatenate(comps, axis=2)
        return base  # (L,N,F)

    def update(self, new_outages_row, new_weather_row, new_tracked_row, new_timestamp):
        """
        new_*_row: (N,) 或 (N,Fw) 的数组
        """
        self.timestamps.append(pd.to_datetime(new_timestamp))
        self.outages_hist = np.concatenate(
            [self.outages_hist[1:], new_outages_row[None, :]], axis=0
        )
        self.weather_hist = np.concatenate(
            [self.weather_hist[1:], new_weather_row[None, :, :]], axis=0
        )
        self.tracked_hist = np.concatenate(
            [self.tracked_hist[1:], new_tracked_row[None, :]], axis=0
        )

    def build_features(self, pred_len, future_timestamps):
        """
        返回 DataFrame（N*pred_len 行）
        """
        base = self._build_base()
        L, N, F_total = base.shape
        last = base[-1]
        mean = base.mean(axis=0)
        std = base.std(axis=0)
        minv = base.min(axis=0)
        maxv = base.max(axis=0)
        t = np.arange(L, dtype=np.float32)
        t_c = t - t.mean()
        denom = (t_c ** 2).sum() + 1e-8
        x_center = base - mean[None, :, :]
        slope = (x_center * t_c[:, None, None]).sum(axis=0) / denom
        emb = np.concatenate([last, mean, std, minv, maxv, slope], axis=1)
        emb_dim = emb.shape[1]

        steps = np.arange(pred_len, dtype=np.float32)
        step_sin = np.sin(2 * np.pi * steps / pred_len)
        step_cos = np.cos(2 * np.pi * steps / pred_len)
        h_norm = steps / (pred_len - 1.0)

        future_timestamps = pd.to_datetime(future_timestamps)
        if self.use_time_encoding:
            te_future_raw, te_future_cols = build_time_encoding(future_timestamps)
            if te_future_cols != self.te_cols:
                raise ValueError("在线未来时间编码列不匹配。")
            if "linear_trend" in self.te_cols:
                lt_idx = self.te_cols.index("linear_trend")
                total_len_train = len(self.timestamps)  # 假定初始已含历史
                factor = (total_len_train - 1)
                future_indices = (total_len_train - 1) + (np.arange(pred_len) + 1)
                te_future_raw[:, lt_idx] = future_indices / max(1, factor)
            target_time_enc = te_future_raw
            target_time_cols = [f"tgt_{c}" for c in self.te_cols]
        else:
            target_time_enc = np.zeros((pred_len, 0))
            target_time_cols = []

        rows = []
        for n in range(N):
            evec = emb[n]
            for h in range(pred_len):
                ft = [
                    *evec.tolist(),
                    float(step_sin[h]),
                    float(step_cos[h]),
                    float(h_norm[h])
                ]
                if self.use_time_encoding:
                    ft.extend(target_time_enc[h].tolist())
                rows.append(ft)
        cols = [f"emb_{i}" for i in range(emb_dim)] + ["step_sin", "step_cos", "h_norm"] + target_time_cols
        return pd.DataFrame(rows, columns=cols)