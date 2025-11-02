#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Simple NetCDF to JSONL converter with ordered weather features
"""

import os
import json
import sys
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

current_working_dir = Path.cwd()  # /workspace/ye/competition
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))
from utils.config import * 

def simple_convert_minimal(nc_path, output_dir):
    
    # Load data
    ds = xr.open_dataset(nc_path)
    timestamps = pd.to_datetime(ds.timestamp.values)
    locations = ds.location.values
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Converting {len(locations)} counties...")
    print(f"Using weather feature names from config: {len(weather_feature_names)} features")
    
    skipped_count = 0
    converted_count = 0
    
    for loc_idx, location in enumerate(locations):
        county_id = loc_idx + 1
        output_file = Path(output_dir) / f"county_{county_id}.jsonl"
        
        # Check if file already exists
        if output_file.exists():
            print(f"  County {county_id}: File already exists, skipping...")
            skipped_count += 1
            continue
        
        records = []
        
        for time_idx, timestamp in enumerate(timestamps):
            record = {
                "timestamp": timestamp.strftime("%Y/%m/%d %H:%M"),
                "location": int(location),
                "county_id": county_id
            }
            
            # Add all variables
            for var_name in ds.data_vars:
                var_data = ds[var_name].isel(timestamp=time_idx, location=loc_idx)
                
                if var_data.ndim == 0:  # Scalar
                    val = float(var_data.values)
                    record[var_name] = val if np.isfinite(val) else None
                else:  # Array (like weather features)
                    vals = var_data.values.flatten()
                    
                    # If it's weather variable, use config feature names
                    if var_name == 'weather' and len(vals) == len(weather_feature_names):
                        for i, (val, feature_name) in enumerate(zip(vals, weather_feature_names)):
                            record[feature_name] = float(val) if np.isfinite(val) else None
                    else:
                        # Other array variables keep original naming
                        for i, val in enumerate(vals):
                            record[f"{var_name}_{i}"] = float(val) if np.isfinite(val) else None
            
            records.append(record)
        
        # Save JSONL
        with open(output_file, 'w') as f:
            for record in records:
                f.write(json.dumps(record) + '\n')
        
        print(f"County {county_id}: {len(records)} records -> {output_file}")
        converted_count += 1
    
    ds.close()
    print(f"Conversion completed! Converted: {converted_count}, Skipped: {skipped_count}")

if __name__ == "__main__":
    nc_file = "/home/lijiaming/workspace/ye/competition/data/test_48h.nc"
    output_dir = "/home/lijiaming/workspace/ye/competition/content/test_48h"
    
    simple_convert_minimal(nc_file, output_dir)
