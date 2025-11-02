import json
import os
from tqdm import tqdm
import numpy as np
import time
import pandas as pd
import xarray as xr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
import os
from pathlib import Path
current_working_dir = Path.cwd()  # /workspace/ye/competition
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))
from utils.config import weather_feature_names

def open_ds(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return xr.open_dataset(path)

SPLIT_DIR = "data/"
JSON_DIR  = "json/"


def main():
    # Load train + test
    ds_train = open_ds(os.path.join(SPLIT_DIR, "test_24h.nc"))
    print("=== Extracting data for all countries and timestamps ===")
    
    print(ds_train.info)
    # # Ensure content folder exists
    # os.makedirs('content/train', exist_ok=True)
    
    # # Process each country
    # for country_idx in range(83):
    #     filename = f'content/train/country_{country_idx+1}.jsonl'
        
    #     with open(filename, 'w', encoding='utf-8') as f:
    #         # Write data for each timestamp
    #         for time_idx in range(24):
    #             # Get data for this country and timestamp
    #             tracked_val = float(ds_train['tracked'][country_idx, time_idx].values)
    #             out_val = float(ds_train['out'][country_idx, time_idx].values)
    #             weather_vals = ds_train['weather'][country_idx, time_idx, :].values
                
    #             # Create JSON object
    #             data_point = {
    #                 "country_id": country_idx + 1,
    #                 "timestamp": time_idx + 1,
    #                 "tracked": tracked_val,
    #                 "out": out_val
    #             }
                
    #             # Add weather features with actual names
    #             for i, val in enumerate(weather_vals):
    #                 data_point[weather_feature_names[i]] = float(val)
                
    #             # Write as JSON line
    #             f.write(json.dumps(data_point) + '\n')

        
        
    #     print(f"Processed {country_idx + 1}/83 countries...")
    
if __name__ == "__main__":
    main()