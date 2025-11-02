#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
安全版本：数据集分割脚本
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import tempfile
import shutil
from pathlib import Path

def split_dataset_safe(input_path):
    """
    安全的数据集分割（使用临时目录）
    """
    
    print(f"📂 Loading dataset: {input_path}")
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp(prefix="dataset_split_")
    print(f"📁 Using temporary directory: {temp_dir}")
    
    try:
        # 加载原始数据
        ds_original = xr.open_dataset(input_path)
        
        print(f"✅ Original dataset loaded:")
        print(f"   Shape: {ds_original.dims}")
        print(f"   Variables: {list(ds_original.data_vars.keys())}")
        
        # 获取数据维度
        total_timesteps = len(ds_original.timestamp)
        print(f"   Total timesteps: {total_timesteps}")
        
        # 确定分割点
        train_end_idx = total_timesteps - 48
        test_24h_start_idx = total_timesteps - 48
        test_24h_end_idx = total_timesteps - 24
        test_48h_start_idx = total_timesteps - 48
        
        print(f"🔪 Split indices:")
        print(f"   Train: 0 to {train_end_idx}")
        print(f"   Test 24h: {test_24h_start_idx} to {test_24h_end_idx}")
        print(f"   Test 48h: {test_48h_start_idx} to {total_timesteps}")
        
        # === 1. 创建训练集 ===
        print("🚂 Creating training dataset...")
        ds_train_small = ds_original.isel(timestamp=slice(0, train_end_idx))
        train_output_path = os.path.join(temp_dir, "train_cleaned_small.nc")
        ds_train_small.to_netcdf(train_output_path)
        print(f"✅ Train dataset saved: {ds_train_small.dims}")
        
        # === 2. 创建24h测试集 ===
        print("🎯 Creating 24h test dataset...")
        ds_test_24h_full = ds_original.isel(timestamp=slice(test_24h_start_idx, test_24h_end_idx))
        ds_test_24h = xr.Dataset({
            'out': ds_test_24h_full['out'],
            'tracked': ds_test_24h_full['tracked']
        }, coords=ds_test_24h_full.coords)
        test_24h_output_path = os.path.join(temp_dir, "test_24h.nc")
        ds_test_24h.to_netcdf(test_24h_output_path)
        print(f"✅ Test 24h dataset saved: {ds_test_24h.dims}")
        
        # === 3. 创建48h测试集 ===
        print("🎯 Creating 48h test dataset...")
        ds_test_48h_full = ds_original.isel(timestamp=slice(test_48h_start_idx, total_timesteps))
        ds_test_48h = xr.Dataset({
            'out': ds_test_48h_full['out'],
            'tracked': ds_test_48h_full['tracked']
        }, coords=ds_test_48h_full.coords)
        test_48h_output_path = os.path.join(temp_dir, "test_48h.nc")
        ds_test_48h.to_netcdf(test_48h_output_path)
        print(f"✅ Test 48h dataset saved: {ds_test_48h.dims}")
        
        # === 4. 生成报告 ===
        report_path = os.path.join(temp_dir, "dataset_split_report.txt")
        with open(report_path, 'w') as f:
            f.write("=== Dataset Split Report ===\n\n")
            f.write(f"Original file: {input_path}\n")
            f.write(f"Temp directory: {temp_dir}\n")
            f.write(f"Split timestamp: {pd.Timestamp.now()}\n\n")
            f.write("=== File Info ===\n")
            f.write(f"train_small.nc: {len(ds_train_small.timestamp)} timesteps\n")
            f.write(f"test_24h.nc: {len(ds_test_24h.timestamp)} timesteps\n")
            f.write(f"test_48h.nc: {len(ds_test_48h.timestamp)} timesteps\n")
        
        # 关闭数据集
        ds_original.close()
        ds_train_small.close()
        ds_test_24h.close()
        ds_test_48h.close()
        
        # 显示文件信息
        print(f"\n🎉 Split completed! Files in temporary directory:")
        for filename in ['train_small.nc', 'test_24h.nc', 'test_48h.nc', 'dataset_split_report.txt']:
            filepath = os.path.join(temp_dir, filename)
            if os.path.exists(filepath):
                size_mb = os.path.getsize(filepath) / 1024 / 1024
                print(f"   ✅ {filename}: {size_mb:.1f} MB")
        
        print(f"\n📁 All files are in: {temp_dir}")
        print(f"📋 Copy them manually to your data directory:")
        print(f"   cp {temp_dir}/*.nc /home/lijiaming/workspace/ye/competition/data/")
        print(f"   cp {temp_dir}/*.txt /home/lijiaming/workspace/ye/competition/data/")
        
        return temp_dir
        
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        # 不删除临时目录，让用户手动处理
        print(f"⚠️  Temporary directory preserved: {temp_dir}")
        raise

def main():
    """主函数"""
    input_path = "/home/lijiaming/workspace/ye/competition/data/train_cleaned.nc"
    
    print("🚀 Starting safe dataset split...")
    print(f"Input: {input_path}")
    
    try:
        temp_dir = split_dataset_safe(input_path)
        print(f"\n✅ Success! Files are in: {temp_dir}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
