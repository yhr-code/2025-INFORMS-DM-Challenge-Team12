"""
无监督特征聚类选择 - 先过滤零方差特征
Unsupervised feature clustering selection - Filter zero variance features first
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 使用你的数据加载工具
import sys
import os
from pathlib import Path

current_working_dir = Path.cwd()
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))

SPLIT_DIR = "data/"
RESULT_DIR = "code/src/unsupervised/Cluster/"
CONFIG_FILE = "code/utils/config.py"

from utils.data_loading import open_ds, extract_arrays
from utils.config import weather_feature_names_cleaned, michigan_counties

def ensure_result_dir():
    """确保结果目录存在"""
    result_path = Path(RESULT_DIR)
    result_path.mkdir(parents=True, exist_ok=True)
    print(f"📁 结果将保存到: {result_path.absolute()}")
    return result_path

def update_config_with_cleaned_features(cleaned_features):
    """
    📝 更新 config.py 文件，添加清理后的特征列表
    
    Parameters:
    -----------
    cleaned_features : list
        清理后的特征名称列表
    """
    
    config_path = Path(CONFIG_FILE)
    print(f"\n📝 更新配置文件: {config_path}")
    
    if not config_path.exists():
        print(f"   ❌ 配置文件不存在: {config_path}")
        return False
    
    try:
        # 读取现有配置文件
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 生成新的清理特征列表
        cleaned_features_str = str(cleaned_features).replace("'", "'")
        
        # 准备要添加的内容
        new_content = f"\n# 清理后的天气特征名称 (移除unknown和零方差特征)\n"
        new_content += f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        new_content += f"# 原始特征数: {len(cleaned_features)} -> 清理后特征数: {len(cleaned_features)}\n"
        new_content += f"weather_feature_names_cleaned = {cleaned_features_str}\n"
        
        # 检查是否已经存在 weather_feature_names_cleaned
        if 'weather_feature_names_cleaned' in content:
            print(f"   🔄 更新现有的 weather_feature_names_cleaned...")
            # 使用正则表达式替换现有的定义
            import re
            pattern = r'# 清理后的天气特征名称.*?weather_feature_names_cleaned = \[.*?\]'
            if re.search(pattern, content, re.DOTALL):
                content = re.sub(pattern, new_content.strip(), content, flags=re.DOTALL)
            else:
                # 如果找不到完整的模式，就简单替换变量定义
                pattern = r'weather_feature_names_cleaned = \[.*?\]'
                if re.search(pattern, content, re.DOTALL):
                    content = re.sub(pattern, f"weather_feature_names_cleaned = {cleaned_features_str}", content, flags=re.DOTALL)
                else:
                    # 如果都找不到，就添加到文件末尾
                    content += new_content
        else:
            print(f"   ➕ 添加新的 weather_feature_names_cleaned...")
            content += new_content
        
        # 写回文件
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"   ✅ 配置文件更新成功！")
        print(f"   📊 清理后特征数: {len(cleaned_features)}")
        print(f"   🔍 前5个特征: {cleaned_features[:5]}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ 更新配置文件失败: {e}")
        return False

def filter_zero_variance_features(X, feature_names, min_variance=0.0):
    """
    🔧 第一步：只过滤真正的零方差特征
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, n_features)
        输入数据
    feature_names : list
        特征名称列表
    min_variance : float
        最小方差阈值 (设为0.0，只移除真正的常数特征)
        
    Returns:
    --------
    X_filtered : array
        过滤后的数据
    valid_names : list
        有效特征名称
    valid_indices : list
        有效特征索引
    removed_info : dict
        被移除特征的信息
    """
    
    print(f"\n🔧 第一步：只过滤零方差特征")
    print(f"{'='*50}")
    
    n_samples, n_features = X.shape
    print(f"原始数据形状: {X.shape}")
    print(f"只移除方差为 {min_variance} 的常数特征")
    
    # 先处理缺失值（用于计算方差）
    print(f"   处理缺失值...")
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    
    # 计算每个特征的方差
    print(f"   计算特征方差...")
    feature_variances = []
    valid_indices = []
    valid_names = []
    zero_var_features = []
    
    for i in range(n_features):
        feature_data = X_imputed[:, i]
        variance = np.var(feature_data)
        feature_variances.append(variance)
        
        # 只移除真正的零方差特征
        if variance <= min_variance:
            zero_var_features.append({
                'index': i,
                'name': feature_names[i],
                'variance': variance,
                'unique_values': len(np.unique(feature_data)),
                'constant_value': feature_data[0] if len(np.unique(feature_data)) == 1 else 'multiple'
            })
        else:
            valid_indices.append(i)
            valid_names.append(feature_names[i])
    
    # 打印统计信息
    print(f"\n📊 方差过滤结果:")
    print(f"   原始特征数: {n_features}")
    print(f"   零方差特征: {len(zero_var_features)}")
    print(f"   有效特征数: {len(valid_indices)}")
    print(f"   保留比例: {len(valid_indices)/n_features:.1%}")
    
    # 显示被移除的特征
    if zero_var_features:
        print(f"\n❌ 零方差特征 ({len(zero_var_features)}个):")
        for feat in zero_var_features:  # 只显示前10个
            if feat['constant_value'] != 'multiple':
                print(f"   - {feat['name']} = {feat['constant_value']} (常数)")
            else:
                print(f"   - {feat['name']} (方差: {feat['variance']:.2e})")
    
    # 方差分布统计
    valid_variances = [feature_variances[i] for i in valid_indices]
    if valid_variances:
        print(f"\n📈 有效特征方差统计:")
        print(f"   最小方差: {min(valid_variances):.2e}")
        print(f"   最大方差: {max(valid_variances):.2e}")
        print(f"   平均方差: {np.mean(valid_variances):.2e}")
        print(f"   中位数方差: {np.median(valid_variances):.2e}")
        
        # 显示极小方差的特征（但保留）
        very_small_var = [v for v in valid_variances if v < 1e-10]
        if very_small_var:
            print(f"   ⚠️  极小方差特征数: {len(very_small_var)} (但保留)")
    
    # 过滤数据
    X_filtered = X_imputed[:, valid_indices]
    
    # 整理移除信息
    removed_info = {
        'zero_variance_features': zero_var_features,
        'total_removed': len(zero_var_features),
        'removal_ratio': len(zero_var_features) / n_features
    }
    
    print(f"\n✅ 方差过滤完成！")
    print(f"   过滤后数据形状: {X_filtered.shape}")
    
    return X_filtered, valid_names, valid_indices, removed_info

def unsupervised_feature_clustering_selection(nc_file_path, target_features=35, method='hierarchical'):
    """
    🔄 无监督特征聚类选择 - 优化版
    """
    
    print(f"🔄 开始无监督特征聚类选择 (方法: {method})...")
    
    # 1. 加载数据
    print(f"📂 加载数据: {nc_file_path}")
    ds = open_ds(nc_file_path)
    y, weather, tracked, ts, locs, feat_names = extract_arrays(ds,weather_feature_names_cleaned)
    
    print(f"📊 数据加载完成:")
    print(f"   时间步数: {weather.shape[0]}")
    print(f"   位置数量: {weather.shape[1]}")
    print(f"   天气特征数: {weather.shape[2]}")
    
    # 2. 预筛选：去除明显无用的特征
    print("\n🔍 预筛选：去除无用特征...")
    
    exclude_keywords = ['unknown']
    
    useful_indices = []
    useful_names = []
    
    for i, name in enumerate(feat_names):
        should_exclude = any(keyword.lower() in str(name).lower() for keyword in exclude_keywords)
        if not should_exclude:
            useful_indices.append(i)
            useful_names.append(str(name))
    
    print(f"   保留特征数: {len(useful_names)}")
    removed_by_keywords = [str(name) for name in feat_names if str(name) not in useful_names]
    print(f"   移除的unknown特征: {len(removed_by_keywords)}个")
    
    # 更新数据
    weather_filtered = weather[:, :, useful_indices]
    
    # 3. 重塑数据
    print("\n🔧 数据预处理...")
    T, L, F_filtered = weather_filtered.shape
    X = weather_filtered.reshape(-1, F_filtered)  # (T*L, F)
    print(f"   重塑后数据形状: {X.shape}")
    
    # 4. 🎯 关键步骤：过滤零方差特征
    X_nonzero, valid_names, valid_indices, removed_info = filter_zero_variance_features(
        X, useful_names, min_variance=0.0
    )
    
    # 🔧 更新config.py文件
    print(f"\n🔧 更新配置文件...")
    cleaned_features = valid_names.copy()  # 这就是最终清理后的特征列表
    update_success = update_config_with_cleaned_features(cleaned_features)
    
    if update_success:
        print(f"   ✅ weather_feature_names_cleaned 已更新到 config.py")
    else:
        print(f"   ⚠️  配置文件更新失败，但继续执行聚类...")
    
    # 5. 标准化特征
    print(f"\n📏 标准化特征...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_nonzero)
    
    # 最终数据清理（防止标准化后出现异常值）
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=3.0, neginf=-3.0)
    
    print(f"   标准化完成，数据形状: {X_scaled.shape}")
    print(f"   数据范围: [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")
    
    # 6. 采样（提高计算效率）
    print(f"\n📊 数据采样...")
    sample_size = X_scaled.shape[0]
    np.random.seed(42)
    sample_indices = np.random.choice(X_scaled.shape[0], sample_size, replace=False)
    X_sample = X_scaled[sample_indices]
    
    print(f"   采样大小: {sample_size}")
    print(f"   采样数据形状: {X_sample.shape}")
    
    # 7. 计算特征相关性矩阵
    print(f"\n🔗 计算特征相关性...")
    
    try:
        # 现在应该不会有NaN了，因为我们已经过滤了零方差特征
        feature_corr_matrix = np.corrcoef(X_sample.T)
        print(f"   ✅ 相关性矩阵计算成功: {feature_corr_matrix.shape}")
        print(f"   NaN数量: {np.isnan(feature_corr_matrix).sum()}")
        print(f"   对角线检查: {np.diag(feature_corr_matrix)[:5]}")  # 应该都是1
        
        # 如果还有少量NaN，进行清理
        if np.isnan(feature_corr_matrix).sum() > 0:
            print(f"   清理少量NaN...")
            feature_corr_matrix = np.nan_to_num(feature_corr_matrix, nan=0.0)
            np.fill_diagonal(feature_corr_matrix, 1.0)
        
        # 确保矩阵对称
        feature_corr_matrix = (feature_corr_matrix + feature_corr_matrix.T) / 2
        
        print(f"   平均绝对相关性: {np.abs(feature_corr_matrix[~np.eye(feature_corr_matrix.shape[0], dtype=bool)]).mean():.3f}")
        
    except Exception as e:
        print(f"   ❌ 相关性计算失败: {e}")
        raise
    
    # 8. 转换为距离矩阵
    print(f"   转换为距离矩阵...")
    feature_distance_matrix = 1 - np.abs(feature_corr_matrix)
    feature_distance_matrix = np.clip(feature_distance_matrix, 0.0, 2.0)
    np.fill_diagonal(feature_distance_matrix, 0.0)
    
    print(f"   距离矩阵范围: [{feature_distance_matrix.min():.3f}, {feature_distance_matrix.max():.3f}]")
    
    # 9. 特征聚类
    print(f"\n🎯 执行特征聚类 (方法: {method})...")
    
    actual_target_features = min(target_features, len(valid_names))
    print(f"   目标聚类数: {actual_target_features}")
    
    if method == 'hierarchical':
        clustering = AgglomerativeClustering(
            n_clusters=actual_target_features,
            metric='precomputed',
            linkage='average'
        )
        cluster_labels = clustering.fit_predict(feature_distance_matrix)
        
    elif method == 'kmeans':
        X_features = X_sample.T  # (n_features, n_samples)
        kmeans = KMeans(n_clusters=actual_target_features, random_state=42, n_init=50)
        cluster_labels = kmeans.fit_predict(X_features)
        
    else:
        raise ValueError(f"不支持的聚类方法: {method}")
    
    print(f"   ✅ 聚类完成，共 {len(np.unique(cluster_labels))} 个簇")
    
    # 10. 从每个簇中选择代表特征
    print(f"\n🏆 从每个簇中选择代表特征...")
    
    selected_indices = []
    selected_names = []
    cluster_info = []
    
    for cluster_id in np.unique(cluster_labels):
        cluster_features = np.where(cluster_labels == cluster_id)[0]
        cluster_feature_names = [valid_names[i] for i in cluster_features]
        
        print(f"   簇 {cluster_id}: {len(cluster_features)} 个特征")
        
        # 选择代表特征：方差最大的
        if len(cluster_features) == 1:
            representative = cluster_features[0]
        else:
            cluster_variances = np.var(X_sample[:, cluster_features], axis=0)
            representative = cluster_features[np.argmax(cluster_variances)]
        
        selected_indices.append(representative)
        selected_names.append(valid_names[representative])
        
        cluster_info.append({
            'cluster_id': int(cluster_id),
            'features': cluster_feature_names,
            'representative': valid_names[representative],
            'representative_index': int(representative),
            'size': len(cluster_features),
            'variance': float(np.var(X_sample[:, representative]))
        })
        
        print(f"     → 代表特征: {valid_names[representative]}")
    
    # 转换回原始索引
    original_indices = []
    for idx in selected_indices:
        valid_idx = valid_indices[idx]
        original_idx = useful_indices[valid_idx]
        original_indices.append(original_idx)
    
    print(f"\n   ✅ 最终选择了 {len(selected_names)} 个代表特征")
    
    # 11. 整理结果
    results = {
        'selected_indices': original_indices,
        'selected_features': selected_names,
        'cluster_labels': cluster_labels.tolist(),
        'cluster_info': cluster_info,
        'feature_correlation_matrix': feature_corr_matrix.tolist(),
        'feature_distance_matrix': feature_distance_matrix.tolist(),
        'valid_feature_names': valid_names,
        'cleaned_feature_names': cleaned_features,  # 添加清理后的特征列表
        'removed_by_keywords': removed_by_keywords,
        'removed_by_variance': removed_info,
        'original_feature_names': [str(name) for name in feat_names],
        'method': method,
        'n_clusters': len(np.unique(cluster_labels)),
        'target_features': target_features,
        'actual_features': len(selected_names),
        'sample_size': sample_size,
        'config_updated': update_success,
        'timestamp': datetime.now().isoformat()
    }
    
    return results

def save_clustering_results(results, result_dir):
    """💾 保存聚类结果到文件"""
    
    result_path = Path(result_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    method = results['method']
    
    print(f"\n💾 保存结果到: {result_path}")
    
    # 1. 保存完整结果 (JSON格式)
    json_file = result_path / f"clustering_results_{method}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"   ✅ JSON结果: {json_file}")
    
    # 2. 保存选择的特征列表 (文本格式)
    txt_file = result_path / f"selected_features_{method}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"无监督特征聚类选择结果\n")
        f.write(f"{'='*50}\n")
        f.write(f"聚类方法: {results['method']}\n")
        f.write(f"时间戳: {results['timestamp']}\n")
        f.write(f"原始特征数: {len(results['original_feature_names'])}\n")
        f.write(f"有效特征数: {len(results['valid_feature_names'])}\n")
        f.write(f"聚类数: {results['n_clusters']}\n")
        f.write(f"选择特征数: {results['actual_features']}\n")
        f.write(f"配置文件更新: {'成功' if results['config_updated'] else '失败'}\n\n")
        
        # 移除特征统计
        removed_var = results['removed_by_variance']
        f.write(f"特征过滤统计:\n")
        f.write(f"  按关键词移除: {len(results['removed_by_keywords'])}个\n")
        f.write(f"  零方差特征: {len(removed_var['zero_variance_features'])}个\n")
        f.write(f"  总移除率: {removed_var['removal_ratio']:.1%}\n\n")
        
        # 清理后的特征列表
        f.write(f"清理后的特征列表 (已写入config.py):\n")
        f.write(f"{'-'*50}\n")
        f.write(f"weather_feature_names_cleaned = {results['cleaned_feature_names']}\n\n")
        
        f.write(f"选择的代表特征列表:\n")
        f.write(f"{'-'*30}\n")
        for i, feat in enumerate(results['selected_features']):
            f.write(f"{i+1:2d}. {feat}\n")
        
        f.write(f"\nPython列表格式:\n")
        f.write(f"selected_weather_features = {results['selected_features']}\n")
        
        f.write(f"\n各簇详情:\n")
        f.write(f"{'-'*50}\n")
        for info in results['cluster_info']:
            f.write(f"簇{info['cluster_id']}: {info['size']}个特征\n")
            f.write(f"  代表特征: {info['representative']}\n")
            if info['size'] <= 20:
                f.write(f"  簇内特征: {', '.join(info['features'])}\n")
            else:
                f.write(f"  簇内特征: {', '.join(info['features'][:3])} ... (共{info['size']}个)\n")
            f.write(f"\n")
    
    print(f"   ✅ 文本结果: {txt_file}")
    
    return {
        'json_file': str(json_file),
        'txt_file': str(txt_file)
    }

def print_clustering_results(results):
    """📊 打印无监督特征聚类结果"""
    
    print(f"\n{'='*80}")
    print(f"🔄 无监督特征聚类选择结果")
    print(f"{'='*80}")
    
    print(f"\n📊 聚类概览:")
    print(f"   聚类方法: {results['method']}")
    print(f"   时间戳: {results['timestamp']}")
    print(f"   原始特征数: {len(results['original_feature_names'])}")
    print(f"   清理后特征数: {len(results['cleaned_feature_names'])}")
    print(f"   聚类数: {results['n_clusters']}")
    print(f"   选择特征数: {results['actual_features']}")
    print(f"   配置文件更新: {'✅ 成功' if results['config_updated'] else '❌ 失败'}")
    
    # 过滤统计
    removed_var = results['removed_by_variance']
    print(f"\n🔧 特征过滤统计:")
    print(f"   按关键词移除: {len(results['removed_by_keywords'])}")
    print(f"   零方差特征: {len(removed_var['zero_variance_features'])}")
    print(f"   总移除率: {removed_var['removal_ratio']:.1%}")
    
    print(f"\n🧹 清理后的特征 (已写入config.py):")
    print(f"   weather_feature_names_cleaned = {results['cleaned_feature_names'][:5]}... (共{len(results['cleaned_feature_names'])}个)")
    
    print(f"\n🏆 最终选择的 {len(results['selected_features'])} 个代表特征:")
    for i, feat in enumerate(results['selected_features']):
        print(f"   {i+1:2d}. {feat}")
    
    # 聚类统计
    cluster_sizes = [info['size'] for info in results['cluster_info']]
    print(f"\n📈 聚类统计:")
    print(f"   最大簇大小: {max(cluster_sizes)}")
    print(f"   最小簇大小: {min(cluster_sizes)}")
    print(f"   平均簇大小: {np.mean(cluster_sizes):.1f}")
    print(f"   单特征簇数: {sum(1 for size in cluster_sizes if size == 1)}")
    
    print(f"\n💾 Python列表格式:")
    print(f"selected_weather_features = {results['selected_features']}")

# 执行聚类选择
if __name__ == "__main__":
    print("🚀 开始执行无监督特征聚类选择...")
    
    # 确保结果目录存在
    result_path = ensure_result_dir()
    
    nc_file_path = SPLIT_DIR + 'train_cleaned.nc'
    
    try:
        # 执行聚类
        results = unsupervised_feature_clustering_selection(
            nc_file_path, 
            target_features=40,
            method='kmeans'
        )
        
        # 打印结果
        print_clustering_results(results)
        
        # 保存结果
        saved_files = save_clustering_results(results, result_path)
        print(f"\n💾 保存的文件:")
        for file_type, file_path in saved_files.items():
            print(f"   {file_type}: {file_path}")
        
        print(f"\n✅ 聚类选择完成！")
        
        if results['config_updated']:
            print(f"\n🎉 config.py 已更新！")
            print(f"   新增变量: weather_feature_names_cleaned")
            print(f"   特征数量: {len(results['cleaned_feature_names'])}")
        
    except Exception as e:
        print(f"\n❌ 执行失败: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n🎉 无监督特征聚类选择完成！")
    print(f"📁 结果保存在: {result_path.absolute()}")
