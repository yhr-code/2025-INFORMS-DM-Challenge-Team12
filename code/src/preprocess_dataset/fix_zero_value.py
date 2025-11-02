"""
修复train_cleaned.nc文件中的异常零值数据点
创建备份版本避免权限问题
"""

import xarray as xr
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path
import shutil

# 添加代码路径
current_working_dir = Path.cwd()
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))

DATA_DIR = "data/"

# 导入你的数据加载工具
from utils.data_loading import open_ds, extract_arrays
from utils.config import weather_feature_names

def check_file_permissions(file_path):
    """
    检查文件权限
    """
    file_path = Path(file_path)
    print(f"🔍 检查文件权限: {file_path}")
    
    if not file_path.exists():
        print("❌ 文件不存在")
        return False
    
    print(f"   - 文件大小: {file_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"   - 可读: {os.access(file_path, os.R_OK)}")
    print(f"   - 可写: {os.access(file_path, os.W_OK)}")
    
    # 检查是否被其他进程占用
    try:
        with open(file_path, 'r+b') as f:
            pass
        print("   - 文件未被占用")
        return True
    except PermissionError:
        print("   - ⚠️ 文件被占用或权限不足")
        return False

def create_backup_and_fix(file_path, backup_suffix="_backup"):
    """
    创建备份并修复
    """
    file_path = Path(file_path)
    backup_path = file_path.parent / f"{file_path.stem}{backup_suffix}{file_path.suffix}"
    fixed_path = file_path.parent / f"{file_path.stem}_fixed{file_path.suffix}"
    
    print(f"📁 文件路径规划:")
    print(f"   - 原文件: {file_path}")
    print(f"   - 备份文件: {backup_path}")
    print(f"   - 修复文件: {fixed_path}")
    
    # 1. 创建备份（如果不存在）
    if not backup_path.exists():
        print(f"📋 创建备份文件...")
        try:
            shutil.copy2(file_path, backup_path)
            print(f"✅ 备份创建成功: {backup_path}")
        except Exception as e:
            print(f"❌ 备份创建失败: {e}")
            return None
    else:
        print(f"📋 备份文件已存在: {backup_path}")
    
    # 2. 从备份文件读取并修复
    return fix_from_backup(backup_path, fixed_path)

def fix_from_backup(backup_path, output_path):
    """
    从备份文件读取并修复
    """
    print(f"🚀 从备份文件开始修复...")
    print(f"   - 读取: {backup_path}")
    print(f"   - 输出: {output_path}")
    
    # 1. 加载数据
    print("\n📂 加载数据...")
    ds = open_ds(backup_path)
    
    # 2. 分析异常模式
    problem_indices, zero_ratios = analyze_zero_patterns_correct(ds)
    
    if not problem_indices:
        print("✅ 数据质量良好，无需修复")
        ds.close()
        return backup_path
    
    # 3. 详细分析异常时间点
    analyze_specific_timestamps(ds, problem_indices)
    
    # 4. 修复数据
    ds_fixed = fix_weather_data_correct(ds, problem_indices)
    
    # 5. 验证修复结果
    verify_fix_results(ds, ds_fixed)
    
    # 6. 保存修复后的数据
    print(f"\n💾 保存修复后的数据到: {output_path}")
    
    try:
        # 尝试简化保存，避免编码问题
        ds_fixed.to_netcdf(output_path)
        print("✅ 保存成功！")
        
        # 验证保存的文件
        print("🔍 验证保存的文件...")
        test_ds = open_ds(output_path)
        print(f"   - 文件大小: {Path(output_path).stat().st_size / 1024 / 1024:.1f} MB")
        print(f"   - 数据形状: {test_ds.weather.shape}")
        test_ds.close()
        
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        ds.close()
        ds_fixed.close()
        return None
    
    # 7. 清理资源
    ds.close()
    ds_fixed.close()
    
    print(f"🎉 修复完成！输出文件: {output_path}")
    return output_path

def analyze_zero_patterns_correct(ds):
    """
    分析数据中的零值模式，找出异常时间点
    """
    print("🔍 分析零值模式...")
    
    # 使用extract_arrays获取转置后的数据 (T, L, F)
    y, weather, tracked, ts, locs, feat_names = extract_arrays(ds)
    
    print(f"\n📊 数据维度:")
    print(f"   - 时间步数: {weather.shape[0]} (T)")
    print(f"   - 位置数: {weather.shape[1]} (L)")
    print(f"   - 特征数: {weather.shape[2]} (F)")
    
    # 分析每个时间步的零值比例
    problem_indices = []
    zero_ratios = []
    
    for t in range(weather.shape[0]):
        time_data = weather[t, :, :]  # (L, F)
        zero_count = np.sum(time_data == 0)
        total_count = time_data.size
        zero_ratio = zero_count / total_count if total_count > 0 else 0
        zero_ratios.append(zero_ratio)
        
        # 如果零值比例超过阈值，标记为异常
        if zero_ratio > 0.8:  # 80%以上为零值
            problem_indices.append(t)
            
            try:
                timestamp_str = pd.to_datetime(ts[t]).strftime('%Y-%m-%d %H:%M:%S')
            except:
                timestamp_str = f"时间索引 {t}"
            
            print(f"🎯 发现异常时间点: {timestamp_str}, 零值比例: {zero_ratio:.3f}")
    
    # 显示零值比例统计
    zero_ratios = np.array(zero_ratios)
    print(f"\n📈 零值比例统计:")
    print(f"   - 平均零值比例: {np.mean(zero_ratios):.3f}")
    print(f"   - 最大零值比例: {np.max(zero_ratios):.3f}")
    print(f"   - 零值比例>50%的时间点数: {np.sum(zero_ratios > 0.5)}")
    print(f"   - 零值比例>80%的时间点数: {np.sum(zero_ratios > 0.8)}")
    
    return problem_indices, zero_ratios

def fix_weather_data_correct(ds, problem_indices):
    """
    修复异常的天气数据点
    """
    if not problem_indices:
        print("✅ 没有需要修复的数据点")
        return ds
    
    print(f"🔧 开始修复 {len(problem_indices)} 个异常时间点...")
    
    # 创建数据集副本
    ds_fixed = ds.copy(deep=True)
    
    # 获取原始数据的维度信息 (location, timestamp, feature)
    L, T, F = ds.weather.shape
    print(f"原始数据维度: L={L}, T={T}, F={F}")
    
    for t_idx in problem_indices:
        if t_idx >= T:
            print(f"⚠️ 跳过超出范围的时间索引: {t_idx} (最大: {T-1})")
            continue
            
        try:
            timestamp_str = pd.to_datetime(ds.timestamp.values[t_idx]).strftime('%Y-%m-%d %H:%M:%S')
        except:
            timestamp_str = f"索引 {t_idx}"
        
        print(f"   🔧 修复时间点: {timestamp_str}")
        
        # 确定前后时间点
        prev_idx = max(0, t_idx - 1)
        next_idx = min(T - 1, t_idx + 1)
        
        # 修复数据 - 维度顺序 (location, timestamp, feature)
        if prev_idx == t_idx:  # 第一个时间点
            print(f"      📍 使用后一个时间点数据")
            ds_fixed.weather.values[:, t_idx, :] = ds_fixed.weather.values[:, next_idx, :]
        elif next_idx == t_idx:  # 最后一个时间点
            print(f"      📍 使用前一个时间点数据")
            ds_fixed.weather.values[:, t_idx, :] = ds_fixed.weather.values[:, prev_idx, :]
        else:  # 中间时间点，使用平均值
            print(f"      📍 使用前后时间点平均值")
            avg_data = (ds_fixed.weather.values[:, prev_idx, :] + ds_fixed.weather.values[:, next_idx, :]) / 2
            ds_fixed.weather.values[:, t_idx, :] = avg_data
        
        # 验证修复结果
        _, weather_fixed, _, _, _, _ = extract_arrays(ds_fixed)
        fixed_data = weather_fixed[t_idx]  # (L, F)
        zero_count = np.sum(fixed_data == 0)
        total_count = fixed_data.size
        fixed_zero_ratio = zero_count / total_count if total_count > 0 else 0
        print(f"      ✅ 修复后零值比例: {fixed_zero_ratio:.3f}")
    
    return ds_fixed

def analyze_specific_timestamps(ds, problem_indices):
    """
    分析具体的异常时间点
    """
    print("\n🔬 详细分析异常时间点...")
    
    for i, t_idx in enumerate(problem_indices[:3]):  # 只看前3个
        print(f"\n异常时间点 {i+1}: 索引 {t_idx}")
        
        try:
            timestamp_str = pd.to_datetime(ds.timestamp.values[t_idx]).strftime('%Y-%m-%d %H:%M:%S')
            print(f"时间: {timestamp_str}")
        except:
            print(f"时间索引: {t_idx}")
        
        # 获取该时间点的数据 (location, feature)
        time_slice = ds.weather.values[:, t_idx, :]  # (L, F)
        
        print(f"数据形状: {time_slice.shape}")
        print(f"零值数量: {np.sum(time_slice == 0)}")
        print(f"总数量: {time_slice.size}")
        print(f"零值比例: {np.sum(time_slice == 0) / time_slice.size:.3f}")
        
        if np.all(time_slice == 0):
            print("⚠️ 整个时间切片都是零值！")
        else:
            print(f"非零值范围: {np.min(time_slice[time_slice != 0]):.3f} ~ {np.max(time_slice):.3f}")

def verify_fix_results(ds_original, ds_fixed):
    """
    验证修复结果
    """
    print("\n🔍 验证修复结果...")
    
    _, weather_orig, _, _, _, _ = extract_arrays(ds_original)
    _, weather_fixed, _, _, _, _ = extract_arrays(ds_fixed)
    
    orig_zeros = np.sum(weather_orig == 0)
    fixed_zeros = np.sum(weather_fixed == 0)
    total_elements = weather_orig.size
    
    print(f"📊 修复前后对比:")
    print(f"   - 修复前零值数量: {orig_zeros:,} ({orig_zeros/total_elements:.3%})")
    print(f"   - 修复后零值数量: {fixed_zeros:,} ({fixed_zeros/total_elements:.3%})")
    print(f"   - 减少零值数量: {orig_zeros - fixed_zeros:,}")
    
    # 检查剩余的高零值比例时间点
    high_zero_times = 0
    for t in range(weather_fixed.shape[0]):
        time_data = weather_fixed[t, :, :]
        zero_ratio = np.sum(time_data == 0) / time_data.size
        if zero_ratio > 0.8:
            high_zero_times += 1
    
    print(f"   - 剩余高零值比例(>80%)时间点: {high_zero_times}")
    
    if high_zero_times == 0:
        print("✅ 修复成功！没有剩余的异常时间点")
    else:
        print("⚠️ 仍有部分异常时间点需要进一步检查")

# 主函数
def main():
    """
    主函数 - 处理权限问题的完整流程
    """
    # 原文件路径
    original_file = Path(DATA_DIR+"train_cleaned.nc")
    
    # 检查原文件
    if not original_file.exists():
        # 尝试在data目录中查找
        data_dir = Path("data")
        if data_dir.exists():
            original_file = data_dir / "train_cleaned.nc"
        
        if not original_file.exists():
            print("❌ 找不到train_cleaned.nc文件")
            return
    
    print(f"🎯 目标文件: {original_file}")
    
    # 检查文件权限
    if not check_file_permissions(original_file):
        print("⚠️ 文件权限有问题，将创建备份进行处理")
    
    # 创建备份并修复
    fixed_file = create_backup_and_fix(original_file)
    
    if fixed_file:
        print(f"\n🎉 处理完成！")
        print(f"   - 原文件: {original_file}")
        print(f"   - 修复文件: {fixed_file}")
        print(f"   - 可以用修复后的文件替换原文件")
    else:
        print("❌ 修复失败")

if __name__ == "__main__":
    main()
