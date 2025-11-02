import xarray as xr
import numpy as np
import os
from typing import Tuple, List

def open_ds(path: str) -> xr.Dataset:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return xr.open_dataset(path)

def extract_arrays(
    ds: "xr.Dataset",
    all_weather_feature_names: List[str],
    selected_features: List[str] = None
):
    # ds dims: (location, timestamp, feature)
    # we want (T, N, F)
    out = ds.out.transpose("timestamp", "location").values.astype(float)          # (T,N)
    tracked = ds.tracked.transpose("timestamp", "location").values.astype(float)  # (T,N)
    weather_full = ds.weather.transpose("timestamp", "location", "feature").values.astype(float)  # (T,N,F_full)

    feat_names = all_weather_feature_names
    if selected_features is not None and len(selected_features) > 0:
        print(f"Selecting {len(selected_features)}/{len(feat_names)} weather features.")
        indices = [feat_names.index(f) for f in selected_features if f in feat_names]
        weather = weather_full[:, :, indices]
        used_names = [feat_names[i] for i in indices]
    else:
        print("Using all weather features.")
        weather = weather_full
        used_names = feat_names

    ts = ds.timestamp.values  # datetime64 array
    locs = list(map(str, ds.location.values))

    return out, tracked, weather, ts, locs, used_names
