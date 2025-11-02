# train_simple_optimized.py
# 优化的简单SARIMAX模型训练脚本
# 改进：更好的数据预处理、模型选择、异常处理和预测后处理

import os
import logging
import numpy as np
import pandas as pd
import xarray as xr
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error
import warnings
from typing import Optional, Tuple, Dict
import matplotlib.pyplot as plt

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# 配置参数
SPLIT_DIR = "data/"
OUT_DIR = "results/baseline_optimized"
MIN_SAMPLES = 10  # 最小样本数
USE_ENSEMBLE = True  # 是否使用多模型集成
APPLY_SMOOTHING = True  # 是否应用平滑处理
REMOVE_OUTLIERS = True  # 是否移除异常值
ADD_TREND_COMPONENT = True  # 是否添加趋势分量

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "diagnostics"), exist_ok=True)


def preprocess_series(y: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    预处理时间序列数据
    """
    y = np.asarray(y, dtype=float).flatten()
    info = {'original_length': len(y), 'outliers_removed': 0, 'zero_ratio': 0}
    
    if len(y) == 0:
        return y, info
    
    # 计算零值比例
    info['zero_ratio'] = np.mean(y == 0)
    
    # 移除异常值（使用IQR方法）
    if REMOVE_OUTLIERS and len(y) > 10:
        Q1 = np.percentile(y, 25)
        Q3 = np.percentile(y, 75)
        IQR = Q3 - Q1
        
        if IQR > 0:
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (y < lower_bound) | (y > upper_bound)
            outliers_count = np.sum(outlier_mask)
            
            if outliers_count > 0 and outliers_count < len(y) * 0.1:  # 最多移除10%的数据
                # 用中位数替换异常值而不是删除
                median_val = np.median(y[~outlier_mask])
                y[outlier_mask] = median_val
                info['outliers_removed'] = outliers_count
    
    # 应用平滑处理
    if APPLY_SMOOTHING and len(y) > 5:
        # 简单移动平均平滑
        window = min(3, len(y) // 3)
        if window >= 2:
            y_smooth = np.convolve(y, np.ones(window)/window, mode='same')
            # 保持边界值不变
            y_smooth[:window//2] = y[:window//2]
            y_smooth[-(window//2):] = y[-(window//2):]
            y = y_smooth
    
    return y, info


def select_best_model(y: np.ndarray) -> Tuple[Optional[object], str, float]:
    """
    为给定序列选择最佳模型
    """
    if len(y) < MIN_SAMPLES:
        return None, "insufficient_data", float('inf')
    
    # 检查序列是否为常数
    if np.allclose(y, y[0], atol=1e-6):
        return None, "constant_series", float('inf')
    
    models_to_try = []
    
    # 1. SARIMAX模型配置
    sarimax_configs = [
        (1, 0, 1),  # 原始配置
        (1, 1, 1),  # 带差分
        (2, 0, 1),  # 更高阶AR
        (1, 0, 2),  # 更高阶MA
        (0, 1, 1),  # 简单ARIMA
    ]
    
    for order in sarimax_configs:
        models_to_try.append(('sarimax', order))
    
    # 2. 指数平滑模型（如果数据足够）
    if len(y) >= 20:
        models_to_try.append(('exp_smooth', None))
    
    best_model = None
    best_model_name = "none"
    best_aic = float('inf')
    
    for model_type, config in models_to_try:
        try:
            if model_type == 'sarimax':
                # 根据数据特征选择是否使用差分
                if config[1] == 1:  # 需要差分
                    # 检查是否需要差分
                    if len(y) > 1:
                        diff_y = np.diff(y)
                        if np.std(diff_y) >= np.std(y):  # 差分后方差没有减小
                            continue
                
                model = SARIMAX(
                    y, 
                    order=config,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                res = model.fit(disp=False, maxiter=100)
                
                # 检查模型质量
                if hasattr(res, 'aic') and not np.isnan(res.aic):
                    if res.aic < best_aic:
                        best_model = res
                        best_model_name = f"sarimax_{config}"
                        best_aic = res.aic
                        
            elif model_type == 'exp_smooth':
                # 指数平滑模型
                model = ExponentialSmoothing(
                    y, 
                    trend='add' if ADD_TREND_COMPONENT else None,
                    seasonal=None,  # 简单起见不考虑季节性
                    damped_trend=True
                )
                res = model.fit(optimized=True)
                
                # 计算AIC（近似）
                fitted_values = res.fittedvalues
                if len(fitted_values) == len(y):
                    mse = np.mean((y - fitted_values) ** 2)
                    n = len(y)
                    k = 3  # 参数数量估计
                    aic_approx = n * np.log(mse) + 2 * k
                    
                    if aic_approx < best_aic:
                        best_model = res
                        best_model_name = "exp_smooth"
                        best_aic = aic_approx
                        
        except Exception as e:
            logger.debug(f"模型 {model_type}_{config} 拟合失败: {e}")
            continue
    
    return best_model, best_model_name, best_aic


def make_ensemble_prediction(models_results: list, steps: int) -> np.ndarray:
    """
    集成多个模型的预测结果
    """
    if not models_results:
        return np.zeros(steps)
    
    predictions = []
    weights = []
    
    for model, model_name, aic in models_results:
        if model is None:
            continue
            
        try:
            if 'sarimax' in model_name:
                pred = model.forecast(steps=steps)
            elif 'exp_smooth' in model_name:
                pred = model.forecast(steps=steps)
            else:
                continue
                
            pred = np.asarray(pred, dtype=float)
            if len(pred) == steps and not np.any(np.isnan(pred)):
                predictions.append(pred)
                # 权重基于AIC（AIC越小权重越大）
                weight = np.exp(-aic / 2) if aic != float('inf') else 0.1
                weights.append(weight)
                
        except Exception as e:
            logger.debug(f"模型 {model_name} 预测失败: {e}")
            continue
    
    if not predictions:
        return np.zeros(steps)
    
    # 加权平均
    predictions = np.array(predictions)
    weights = np.array(weights)
    weights = weights / np.sum(weights)  # 标准化权重
    
    ensemble_pred = np.average(predictions, axis=0, weights=weights)
    
    return ensemble_pred


def safe_fit_and_predict(y: np.ndarray, steps_24: int, steps_48: int, county_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    安全拟合模型并生成预测
    """
    # 预处理数据
    y_processed, preprocess_info = preprocess_series(y)
    
    logger.debug(f"县 {county_name}: 原始长度={preprocess_info['original_length']}, "
                f"零值比例={preprocess_info['zero_ratio']:.3f}, "
                f"异常值移除={preprocess_info['outliers_removed']}")
    
    if len(y_processed) < MIN_SAMPLES:
        logger.warning(f"县 {county_name} 数据不足: {len(y_processed)} < {MIN_SAMPLES}")
        return np.zeros(steps_24), np.zeros(steps_48)
    
    if USE_ENSEMBLE:
        # 尝试多个模型
        models_results = []
        
        # 尝试不同的模型配置
        for i in range(3):  # 尝试3个最佳模型
            model, model_name, aic = select_best_model(y_processed)
            if model is not None:
                models_results.append((model, model_name, aic))
                # 为下一次尝试稍微修改数据（添加小量噪声）
                if i < 2:
                    noise_scale = np.std(y_processed) * 0.01
                    y_processed = y_processed + np.random.normal(0, noise_scale, len(y_processed))
        
        # 集成预测
        pred_48 = make_ensemble_prediction(models_results, steps_48)
        pred_24 = make_ensemble_prediction(models_results, steps_24)
        
        logger.debug(f"县 {county_name} 使用集成方法，模型数量: {len(models_results)}")
        
    else:
        # 单一最佳模型
        model, model_name, aic = select_best_model(y_processed)
        
        if model is None:
            logger.warning(f"县 {county_name} 无法拟合模型")
            # 使用历史均值作为预测
            historical_mean = np.mean(y_processed) if len(y_processed) > 0 else 0.0
            pred_24 = np.full(steps_24, max(0, historical_mean))
            pred_48 = np.full(steps_48, max(0, historical_mean))
        else:
            try:
                if 'sarimax' in model_name:
                    pred_48 = np.asarray(model.forecast(steps=steps_48), dtype=float)
                    pred_24 = np.asarray(model.forecast(steps=steps_24), dtype=float)
                elif 'exp_smooth' in model_name:
                    pred_48 = np.asarray(model.forecast(steps=steps_48), dtype=float)
                    pred_24 = np.asarray(model.forecast(steps=steps_24), dtype=float)
                else:
                    raise ValueError(f"未知模型类型: {model_name}")
                    
                logger.debug(f"县 {county_name} 使用模型: {model_name}, AIC: {aic:.2f}")
                
            except Exception as e:
                logger.error(f"县 {county_name} 预测失败: {e}")
                historical_mean = np.mean(y_processed)
                pred_24 = np.full(steps_24, max(0, historical_mean))
                pred_48 = np.full(steps_48, max(0, historical_mean))
    
    # 后处理预测结果
    pred_24 = post_process_predictions(pred_24, y_processed)
    pred_48 = post_process_predictions(pred_48, y_processed)
    
    return pred_24, pred_48


def post_process_predictions(pred: np.ndarray, historical_data: np.ndarray) -> np.ndarray:
    """
    后处理预测结果
    """
    pred = np.asarray(pred, dtype=float)
    
    # 确保非负
    pred = np.maximum(pred, 0)
    
    # 处理异常值
    if len(pred) > 0 and len(historical_data) > 0:
        historical_max = np.max(historical_data)
        historical_mean = np.mean(historical_data)
        historical_std = np.std(historical_data)
        
        # 如果预测值过大，进行调整
        reasonable_max = historical_mean + 3 * historical_std
        reasonable_max = max(reasonable_max, historical_max * 1.5)  # 至少是历史最大值的1.5倍
        
        pred = np.minimum(pred, reasonable_max)
        
        # 如果所有预测都是0但历史数据不全是0，给一个小的正值
        if np.all(pred == 0) and historical_mean > 0:
            pred = np.full_like(pred, historical_mean * 0.1)
    
    # 平滑处理（避免剧烈跳跃）
    if len(pred) > 1:
        for i in range(1, len(pred)):
            if pred[i] > pred[i-1] * 3:  # 如果增长超过3倍
                pred[i] = pred[i-1] * 1.5  # 限制为1.5倍增长
    
    return pred


def create_diagnostic_plots(df24: pd.DataFrame, df48: pd.DataFrame, counties: list):
    """
    创建诊断图表
    """
    logger.info("创建诊断图表...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 预测分布
    pred_24_nonzero = df24[df24['pred'] > 0]['pred']
    pred_48_nonzero = df48[df48['pred'] > 0]['pred']
    
    if len(pred_24_nonzero) > 0:
        axes[0, 0].hist(pred_24_nonzero, bins=50, alpha=0.7, label='24h')
        axes[0, 0].set_yscale('log')
    if len(pred_48_nonzero) > 0:
        axes[0, 0].hist(pred_48_nonzero, bins=50, alpha=0.7, label='48h')
        axes[0, 0].set_yscale('log')
    axes[0, 0].set_xlabel('Prediction Value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Prediction Distribution (Non-zero)')
    axes[0, 0].legend()
    
    # 2. 零值比例
    zero_ratio_24 = df24.groupby('location')['pred'].apply(lambda x: (x == 0).mean())
    zero_ratio_48 = df48.groupby('location')['pred'].apply(lambda x: (x == 0).mean())
    
    axes[0, 1].hist([zero_ratio_24.values, zero_ratio_48.values], 
                   bins=20, alpha=0.7, label=['24h', '48h'])
    axes[0, 1].set_xlabel('Zero Ratio')
    axes[0, 1].set_ylabel('County Count')
    axes[0, 1].set_title('Zero Prediction Ratio by County')
    axes[0, 1].legend()
    
    # 3. 预测时间序列（样本县）
    sample_counties = np.random.choice(counties, min(5, len(counties)), replace=False)
    
    for county in sample_counties:
        county_24 = df24[df24['location'] == county]
        axes[0, 2].plot(county_24['timestamp'], county_24['pred'], 
                       label=county, alpha=0.7, linewidth=1)
    axes[0, 2].set_xlabel('Time')
    axes[0, 2].set_ylabel('Prediction')
    axes[0, 2].set_title('24h Prediction Time Series (Sample Counties)')
    axes[0, 2].legend(fontsize=8)
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # 4. 预测统计
    pred_stats_24 = df24.groupby('location')['pred'].agg(['mean', 'std', 'max'])
    pred_stats_48 = df48.groupby('location')['pred'].agg(['mean', 'std', 'max'])
    
    axes[1, 0].scatter(pred_stats_24['mean'], pred_stats_24['std'], alpha=0.6, label='24h')
    axes[1, 0].scatter(pred_stats_48['mean'], pred_stats_48['std'], alpha=0.6, label='48h')
    axes[1, 0].set_xlabel('Mean Prediction')
    axes[1, 0].set_ylabel('Std Prediction')
    axes[1, 0].set_title('Prediction Mean vs Std by County')
    axes[1, 0].legend()
    
    # 5. 预测范围
    pred_range_24 = df24.groupby('location')['pred'].apply(lambda x: x.max() - x.min())
    pred_range_48 = df48.groupby('location')['pred'].apply(lambda x: x.max() - x.min())
    
    axes[1, 1].hist([pred_range_24.values, pred_range_48.values], 
                   bins=30, alpha=0.7, label=['24h', '48h'])
    axes[1, 1].set_xlabel('Prediction Range (Max - Min)')
    axes[1, 1].set_ylabel('County Count')
    axes[1, 1].set_title('Prediction Range Distribution')
    axes[1, 1].legend()
    
    # 6. 48h vs 24h 预测对比
    pred_mean_24 = df24.groupby('location')['pred'].mean()
    pred_mean_48 = df48.groupby('location')['pred'].mean()
    
    # 对齐数据
    common_counties = set(pred_mean_24.index) & set(pred_mean_48.index)
    if common_counties:
        aligned_24 = [pred_mean_24[c] for c in common_counties]
        aligned_48 = [pred_mean_48[c] for c in common_counties]
        
        axes[1, 2].scatter(aligned_24, aligned_48, alpha=0.6)
        max_val = max(max(aligned_24), max(aligned_48))
        axes[1, 2].plot([0, max_val], [0, max_val], 'r--', alpha=0.5)
        axes[1, 2].set_xlabel('24h Mean Prediction')
        axes[1, 2].set_ylabel('48h Mean Prediction')
        axes[1, 2].set_title('24h vs 48h Mean Predictions')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "diagnostics", "prediction_diagnostics.png"), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info("诊断图表已保存")


def main():
    """
    主函数
    """
    method_name = "集成优化" if USE_ENSEMBLE else "单模型优化"
    logger.info(f"开始{method_name}SARIMAX训练")
    logger.info(f"配置: MIN_SAMPLES={MIN_SAMPLES}, USE_ENSEMBLE={USE_ENSEMBLE}")
    logger.info(f"      APPLY_SMOOTHING={APPLY_SMOOTHING}, REMOVE_OUTLIERS={REMOVE_OUTLIERS}")
    
    # 加载数据
    logger.info("加载数据...")
    ds_train = xr.open_dataset(os.path.join(SPLIT_DIR, "train_cleaned.nc"))
    ds_test24 = xr.open_dataset(os.path.join(SPLIT_DIR, "test_24h.nc"))
    ds_test48 = xr.open_dataset(os.path.join(SPLIT_DIR, "test_48h.nc"))

    counties = list(ds_train.location.values)
    ts24 = pd.to_datetime(ds_test24.timestamp.values)
    ts48 = pd.to_datetime(ds_test48.timestamp.values)
    
    logger.info(f"处理 {len(counties)} 个县")
    logger.info(f"24h预测步数: {len(ts24)}, 48h预测步数: {len(ts48)}")

    rows24 = []
    rows48 = []
    
    # 设置随机种子
    np.random.seed(42)

    for i, county in enumerate(counties):
        if i % 20 == 0:  # 每20个县输出进度
            logger.info(f"处理进度: {i+1}/{len(counties)} ({(i+1)/len(counties)*100:.1f}%)")
        
        try:
            y_train = ds_train.out.sel(location=county).values.astype(float).flatten()
            
            pred24, pred48 = safe_fit_and_predict(
                y_train, len(ts24), len(ts48), county
            )
            
            # 收集结果
            rows24.append(pd.DataFrame({
                "timestamp": ts24,
                "location": county,
                "pred": pred24
            }))
            rows48.append(pd.DataFrame({
                "timestamp": ts48,
                "location": county,
                "pred": pred48
            }))
            
        except Exception as e:
            logger.error(f"县 {county} 处理失败: {e}")
            # 使用零预测作为fallback
            rows24.append(pd.DataFrame({
                "timestamp": ts24,
                "location": county,
                "pred": np.zeros(len(ts24))
            }))
            rows48.append(pd.DataFrame({
                "timestamp": ts48,
                "location": county,
                "pred": np.zeros(len(ts48))
            }))

    # 合并结果
    logger.info("合并结果...")
    df24 = pd.concat(rows24, ignore_index=True)
    df48 = pd.concat(rows48, ignore_index=True)
    
    # 排序
    df24 = df24.sort_values(["timestamp", "location"]).reset_index(drop=True)
    df48 = df48.sort_values(["timestamp", "location"]).reset_index(drop=True)

    # 保存结果
    output_24 = os.path.join(OUT_DIR, "sarimax_pred_24h.csv")
    output_48 = os.path.join(OUT_DIR, "sarimax_pred_48h.csv")
    
    df24.to_csv(output_24, index=False)
    df48.to_csv(output_48, index=False)

    logger.info("预测结果已保存:")
    logger.info(f"  24h: {output_24}")
    logger.info(f"  48h: {output_48}")
    
    # 输出统计信息
    logger.info("\n预测统计:")
    logger.info(f"24h预测 - 均值: {df24['pred'].mean():.4f}, 标准差: {df24['pred'].std():.4f}")
    logger.info(f"        - 最大值: {df24['pred'].max():.4f}, 零值比例: {(df24['pred'] == 0).mean():.4f}")
    logger.info(f"48h预测 - 均值: {df48['pred'].mean():.4f}, 标准差: {df48['pred'].std():.4f}")
    logger.info(f"        - 最大值: {df48['pred'].max():.4f}, 零值比例: {(df48['pred'] == 0).mean():.4f}")
    
    # 创建诊断图表
    try:
        create_diagnostic_plots(df24, df48, counties)
    except Exception as e:
        logger.warning(f"创建诊断图表失败: {e}")

    # 清理资源
    ds_train.close()
    ds_test24.close() 
    ds_test48.close()
    
    logger.info(f"{method_name}SARIMAX训练完成!")


if __name__ == "__main__":
    main()
