import pandas as pd
import numpy as np
import xarray as xr
from math import sqrt

pred_csv = "results/V6/patchtst_h48_pred.csv"
test_nc  = "data/test_48h.nc"   # 只需要包含 out (location,timestamp)
truth_var = "out"               # 你的 nc 中变量名就是 out
loc_col_name = "location"       # 合并后使用的列名

# 1. 读取预测
df_pred = pd.read_csv(pred_csv)
# 预测文件里 location 是整数，转成字符串以匹配 nc 的 <U5
df_pred[loc_col_name] = df_pred[loc_col_name].astype(str).str.strip()
df_pred['timestamp'] = pd.to_datetime(df_pred['timestamp'])

# 2. 读取 nc (注意维度顺序)
ds = xr.open_dataset(test_nc)
if truth_var not in ds.data_vars:
    raise ValueError(f"nc 中找不到变量 {truth_var}, 可用变量: {list(ds.data_vars)}")

# out: (location, timestamp)
truth_da = ds[truth_var]

# 如果不是 (location, timestamp) 维度，提醒
if truth_da.dims != ('location','timestamp'):
    print("WARNING: out dims =", truth_da.dims, "将尝试转置到 ('location','timestamp')")
    truth_da = truth_da.transpose('location','timestamp')

# 3. 转长表
# to_dataframe 后索引层次是 (location, timestamp)
df_truth = truth_da.to_dataframe(name='truth').reset_index()
df_truth['timestamp'] = pd.to_datetime(df_truth['timestamp'])
df_truth[loc_col_name] = df_truth['location'].astype(str).str.strip()

# 4. 合并
expected = len(df_truth)
df_merge = pd.merge(df_truth, df_pred, on=['timestamp', loc_col_name], how='inner')
got = len(df_merge)
print(f"[合并] 预期={expected} 实得={got}  缺失真值={expected-got}  预测多余={len(df_pred)-got}")

if got == 0:
    raise SystemExit("无匹配记录，检查 location/timestamp 是否一致")

# 5. 基本统计
truth_vals = df_merge['truth'].values
pred_vals  = df_merge['pred'].values

def describe(arr, tag):
    return f"{tag}: mean={arr.mean():.3f} median={np.median(arr):.3f} p90={np.percentile(arr,90):.3f} p95={np.percentile(arr,95):.3f} max={arr.max():.3f}"
print(describe(truth_vals, "Truth"))
print(describe(pred_vals,  "Pred "))

print(">0 比例  truth={:.4f} pred={:.4f}".format((truth_vals>0).mean(), (pred_vals>0).mean()))

# overall RMSE
rmse = np.sqrt(np.mean((truth_vals - pred_vals)**2))
print("Overall RMSE:", rmse)

# per-county RMSE（与你训练里 “per-county 平均RMSE” 含义一致）
county_rmses = []
for loc, g in df_merge.groupby(loc_col_name):
    r = np.sqrt(np.mean((g.truth.values - g.pred.values)**2))
    county_rmses.append(r)
mean_county_rmse = np.mean(county_rmses)
print("Per-county mean RMSE:", mean_county_rmse)

# 6. 极端值比例
t_p99 = np.percentile(truth_vals, 99) if (truth_vals>0).any() else 0
if t_p99 > 0:
    extreme_ratio = (pred_vals > t_p99 * 3).mean()
else:
    extreme_ratio = (pred_vals > 0).mean()
print(f"Pred > Truth_P99*3 比例: {extreme_ratio:.4f} (Truth_P99={t_p99:.3f})")

# 7. 保存诊断
df_merge.to_csv("results/V6/h48_truth_pred_merged.csv", index=False)
print("合并结果已保存: results/V6/h48_truth_pred_merged.csv")
