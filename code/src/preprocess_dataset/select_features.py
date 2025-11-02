"""
Complete weather feature selection for outage prediction using existing data loading utilities
使用现有数据加载工具的完整停电预测天气特征筛选代码
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# 使用你的数据加载工具
import sys
import os
from pathlib import Path

current_working_dir = Path.cwd()  # /workspace/ye/competition
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))

SPLIT_DIR = "data/"

from utils.data_loading import open_ds, extract_arrays

def load_weather_data_for_selection(nc_file_path):
    """
    🔄 使用现有工具加载天气数据用于特征筛选
    
    Parameters:
    -----------
    nc_file_path : str
        NetCDF文件路径
        
    Returns:
    --------
    tuple
        (y, weather, feat_names, ds)
    """
    
    print(f"📂 加载数据: {nc_file_path}")
    
    # 使用你的数据加载函数
    ds = open_ds(nc_file_path)
    y, weather, tracked, ts, locs, feat_names = extract_arrays(ds)
    
    print(f"📊 数据加载完成:")
    print(f"   时间步数: {weather.shape[0]}")
    print(f"   位置数量: {weather.shape[1]}")
    print(f"   天气特征数: {weather.shape[2]}")
    print(f"   停电数据形状: {y.shape}")
    print(f"   特征名称数量: {len(feat_names)}")
    
    return y, weather, feat_names, ds

def select_weather_features_for_outage(nc_file_path, target_features=35):
    """
    🎯 专门为停电预测筛选天气特征
    """
    
    print("🌤️ 开始为停电预测筛选天气特征...")
    
    # 1. 加载数据
    y, weather, feat_names, ds = load_weather_data_for_selection(nc_file_path)
    
    print(f"📊 原始特征数: {len(feat_names)}")
    print(f"🎯 目标特征数: {target_features}")
    
    # 2. 预筛选：去除明显无用的特征
    print("\n🔍 第一步：预筛选...")
    
    # 去除unknown特征和一些明显不相关的特征
    exclude_keywords = ['unknown', 'SBT']  # SBT可能是某种编码，不是气象要素
    
    useful_indices = []
    useful_names = []
    
    for i, name in enumerate(feat_names):
        # 检查是否包含排除关键词
        should_exclude = any(keyword.lower() in str(name).lower() for keyword in exclude_keywords)
        
        if not should_exclude:
            useful_indices.append(i)
            useful_names.append(str(name))
    
    print(f"   去除无用特征后: {len(useful_names)}个特征")
    removed_features = [str(name) for name in feat_names if str(name) not in useful_names]
    if removed_features:
        print(f"   去除的特征: {removed_features}")
    
    # 更新数据
    weather_filtered = weather[:, :, useful_indices]
    
    # 3. 基于物理意义的重要性评分
    print("\n🌡️ 第二步：物理重要性评分...")
    
    # 定义与停电相关的气象要素重要性
    outage_physics_weights = {
        # 极端天气 - 最重要 (直接导致停电)
        'wind': {'keywords': ['gust', 'u10', 'v10', 'u', 'v', 'ustm', 'vstm'], 'weight': 10},
        'ice_storm': {'keywords': ['frzr', 'cicep', 'cfrzr'], 'weight': 9},
        'lightning': {'keywords': ['ltng', 'cape', 'cin'], 'weight': 8},
        'hail': {'keywords': ['hail'], 'weight': 8},
        
        # 温度相关 - 重要 (影响用电需求和设备)
        'temperature': {'keywords': ['t2m', 't', 'pt'], 'weight': 7},
        'freezing': {'keywords': ['d2m'], 'weight': 6},
        
        # 降水相关 - 重要 (影响电力设备)
        'precipitation': {'keywords': ['tp', 'prate', 'crain', 'csnow'], 'weight': 6},
        'snow': {'keywords': ['sde', 'snowc', 'sdwe'], 'weight': 5},
        
        # 压力系统 - 中等重要 (预示天气变化)
        'pressure': {'keywords': ['sp', 'pres', 'mslma'], 'weight': 4},
        
        # 云量和能见度 - 中等重要
        'clouds': {'keywords': ['tcc', 'hcc', 'mcc', 'lcc'], 'weight': 3},
        'visibility': {'keywords': ['vis'], 'weight': 4},
        
        # 其他气象要素
        'radiation': {'keywords': ['sdswrf', 'sdlwrf', 'suswrf', 'sulwrf'], 'weight': 2},
        'humidity': {'keywords': ['r', 'r2', 'pwat', 'sh2'], 'weight': 2},
        'surface': {'keywords': ['blh', 'fricv', 'gflux'], 'weight': 1}
    }
    
    # 计算物理重要性得分
    physics_scores = np.zeros(len(useful_names))
    
    print("   特征物理重要性匹配:")
    for i, feat_name in enumerate(useful_names):
        feat_lower = str(feat_name).lower()
        max_score = 0
        matched_category = "其他"
        
        for category, info in outage_physics_weights.items():
            for keyword in info['keywords']:
                if keyword in feat_lower:
                    if info['weight'] > max_score:
                        max_score = info['weight']
                        matched_category = category
        
        # 如果没有匹配到关键词，给个基础分
        if max_score == 0:
            max_score = 1
            
        physics_scores[i] = max_score
        
        if i < 15:  # 打印前15个特征的匹配情况
            print(f"     {feat_name:15s} -> {matched_category:15s} (得分: {max_score})")
    
    print(f"   物理重要性评分完成")
    
    # 4. 数据预处理
    print("\n🔧 第三步：数据预处理...")
    
    T, L, F_filtered = weather_filtered.shape
    X = weather_filtered.reshape(-1, F_filtered)  # (T*L, F)
    y_flat = y.reshape(-1)  # (T*L,)
    
    print(f"   数据形状: X={X.shape}, y={y_flat.shape}")
    
    # 处理缺失值
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    
    # 检查数据质量
    nan_counts = np.isnan(X).sum(axis=0)
    if nan_counts.max() > 0:
        print(f"   处理了缺失值，最多缺失: {nan_counts.max()}个")
    
    print(f"   数据预处理完成")
    
    # 5. 随机森林重要性
    print("\n🌲 第四步：随机森林重要性...")
    
    try:
        # 使用较小的样本以加快速度
        sample_size = min(50000, len(X_imputed))
        sample_indices = np.random.choice(len(X_imputed), sample_size, replace=False)
        
        rf = RandomForestRegressor(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1, 
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5
        )
        
        rf.fit(X_imputed[sample_indices], y_flat[sample_indices])
        rf_importance = rf.feature_importances_
        
        print(f"   随机森林训练完成 (样本数: {sample_size})")
        print(f"   最高RF重要性: {rf_importance.max():.6f}")
        
    except Exception as e:
        print(f"   ⚠️ 随机森林失败: {e}")
        print(f"   使用方差作为替代重要性")
        rf_importance = np.var(X_imputed, axis=0)
        rf_importance = rf_importance / np.sum(rf_importance)
    
    # 6. 相关性分析
    print("\n📊 第五步：相关性分析...")
    
    # 与目标的相关性
    target_correlations = []
    for i in range(F_filtered):
        try:
            # 过滤掉无效值
            valid_mask = ~(np.isnan(X_imputed[:, i]) | np.isnan(y_flat))
            if valid_mask.sum() > 100:  # 至少要有100个有效样本
                corr = np.corrcoef(X_imputed[valid_mask, i], y_flat[valid_mask])[0, 1]
                target_correlations.append(abs(corr) if not np.isnan(corr) else 0)
            else:
                target_correlations.append(0)
        except:
            target_correlations.append(0)
    
    target_correlations = np.array(target_correlations)
    
    print(f"   相关性分析完成")
    print(f"   最高相关性: {target_correlations.max():.4f}")
    print(f"   平均相关性: {target_correlations.mean():.4f}")
    
    # 7. 综合评分
    print("\n🏆 第六步：综合评分...")
    
    # 归一化各个得分
    physics_norm = physics_scores / np.max(physics_scores)
    rf_norm = rf_importance / (np.max(rf_importance) + 1e-10)
    corr_norm = target_correlations / (np.max(target_correlations) + 1e-10)
    
    # 加权综合得分
    final_scores = (
        0.4 * physics_norm +      # 物理意义权重最高
        0.35 * rf_norm +          # 随机森林重要性
        0.25 * corr_norm          # 相关性
    )
    
    print(f"   综合评分完成")
    
    # 8. 去冗余选择
    print("\n🔄 第七步：去冗余选择...")
    
    # 按得分排序
    sorted_indices = np.argsort(final_scores)[::-1]
    
    # 选择特征，避免高度相关的特征
    selected_indices = []
    selected_names = []
    
    # 计算特征间相关性矩阵（使用样本以加快速度）
    sample_size_corr = min(10000, len(X_imputed))
    sample_indices_corr = np.random.choice(len(X_imputed), sample_size_corr, replace=False)
    X_sample = X_imputed[sample_indices_corr]
    
    try:
        corr_matrix = np.corrcoef(X_sample.T)
        print(f"   计算了特征间相关性矩阵 ({corr_matrix.shape})")
    except:
        print("   相关性矩阵计算失败，跳过去冗余步骤")
        corr_matrix = np.eye(F_filtered)
    
    correlation_threshold = 0.85
    
    for idx in sorted_indices:
        if len(selected_indices) >= target_features:
            break
            
        # 检查与已选特征的相关性
        is_redundant = False
        for selected_idx in selected_indices:
            try:
                if abs(corr_matrix[idx, selected_idx]) > correlation_threshold:
                    is_redundant = True
                    break
            except:
                pass  # 如果相关性计算失败，不认为是冗余的
        
        if not is_redundant:
            selected_indices.append(idx)
            selected_names.append(useful_names[idx])
    
    # 如果选择的特征不够，补充得分最高的
    while len(selected_indices) < target_features and len(selected_indices) < len(useful_names):
        for idx in sorted_indices:
            if idx not in selected_indices:
                selected_indices.append(idx)
                selected_names.append(useful_names[idx])
                if len(selected_indices) >= target_features:
                    break
    
    # 转换回原始索引
    original_indices = [useful_indices[i] for i in selected_indices]
    
    print(f"   最终选择了 {len(selected_indices)} 个特征")
    
    # 9. 结果整理
    results = {
        'selected_indices': original_indices,
        'selected_features': selected_names,
        'physics_scores': physics_scores[selected_indices],
        'rf_importance': rf_importance[selected_indices],
        'target_correlations': target_correlations[selected_indices],
        'final_scores': final_scores[selected_indices],
        'removed_features': removed_features,
        'all_feature_names': feat_names
    }
    
    return results

def print_outage_feature_selection_results(results):
    """📊 打印停电预测特征选择结果"""
    
    print(f"\n{'='*90}")
    print(f"⚡ 停电预测天气特征筛选结果")
    print(f"{'='*90}")
    
    if results['removed_features']:
        print(f"\n🗑️ 预筛选去除的特征 ({len(results['removed_features'])}个):")
        print(f"   {', '.join(results['removed_features'])}")
    
    print(f"\n🏆 最终选择的 {len(results['selected_features'])} 个特征:")
    print(f"{'序号':<4} {'特征名':<15} {'物理重要性':<10} {'RF重要性':<10} {'目标相关性':<10} {'综合得分':<10}")
    print("-" * 80)
    
    for i, (feat, phys, rf_imp, corr, final) in enumerate(zip(
        results['selected_features'],
        results['physics_scores'],
        results['rf_importance'], 
        results['target_correlations'],
        results['final_scores']
    )):
        print(f"{i+1:<4} {feat:<15} {phys:<10.3f} {rf_imp:<10.4f} {corr:<10.4f} {final:<10.3f}")
    
    # 按类别分组显示
    print(f"\n📋 按气象要素分类:")
    
    categories = {
        '🌪️ 风相关': ['gust', 'u10', 'v10', 'u', 'v', 'ustm', 'vstm'],
        '❄️ 冰雪相关': ['frzr', 'cicep', 'cfrzr', 'sde', 'snowc', 'sdwe', 'csnow'],
        '⚡ 雷电相关': ['ltng', 'cape', 'cin', 'hail'],
        '🌡️ 温度相关': ['t2m', 't', 'pt', 'd2m'],
        '🌧️ 降水相关': ['tp', 'prate', 'crain'],
        '☁️ 云量相关': ['tcc', 'hcc', 'mcc', 'lcc'],
        '📊 压力相关': ['sp', 'pres', 'mslma'],
        '🔍 其他': []
    }
    
    for category, keywords in categories.items():
        category_features = []
        for feat in results['selected_features']:
            feat_lower = str(feat).lower()
            if any(keyword in feat_lower for keyword in keywords):
                category_features.append(feat)
        
        if category_features:
            print(f"   {category}: {', '.join(category_features)}")
    
    # 未分类的特征
    uncategorized = []
    for feat in results['selected_features']:
        feat_lower = str(feat).lower()
        is_categorized = False
        for keywords in categories.values():
            if any(keyword in feat_lower for keyword in keywords):
                is_categorized = True
                break
        if not is_categorized:
            uncategorized.append(feat)
    
    if uncategorized:
        print(f"   🔍 其他: {', '.join(uncategorized)}")
    
    print(f"\n💾 Python列表格式:")
    print(f"selected_weather_features = {results['selected_features']}")
    
    print(f"\n📈 统计信息:")
    print(f"   原始特征数: {len(results['all_feature_names'])}")
    print(f"   预筛选后: {len(results['all_feature_names']) - len(results['removed_features'])}")
    print(f"   最终选择: {len(results['selected_features'])}")
    print(f"   压缩比例: {len(results['selected_features'])/len(results['all_feature_names']):.1%}")

# 执行筛选
if __name__ == "__main__":
    # 执行特征筛选
    print("🚀 开始执行天气特征筛选...")
    
    # 修改为你的文件路径
    nc_file_path = SPLIT_DIR+'train_cleaned.nc'
    
    results = select_weather_features_for_outage(nc_file_path, target_features=35)
    
    # 打印结果
    print_outage_feature_selection_results(results)
    
    print("\n✅ 特征筛选完成！")
