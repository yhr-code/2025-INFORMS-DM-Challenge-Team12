import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path

# Data directory configuration
SPLIT_DIR = "data/"

def interpolate_zeros_1d(arr):
    """
    Interpolate zero values in a 1D array
    Fill zeros with the average of preceding and following non-zero values
    Handle edge cases properly (first/last elements)
    """
    arr = arr.copy()
    n = len(arr)
    
    # Find all zero value positions
    zero_mask = (arr == 0)
    
    if not zero_mask.any():
        return arr  # No zeros, return directly
    
    # Find all non-zero value positions
    nonzero_indices = np.where(~zero_mask)[0]
    
    if len(nonzero_indices) == 0:
        # If all zeros, replace with a small positive number (avoid division by zero)
        return np.full_like(arr, 0.001)
    
    # Handle special case: if only one non-zero value exists
    if len(nonzero_indices) == 1:
        arr[zero_mask] = arr[nonzero_indices[0]]
        return arr
    
    # Interpolate each zero value
    for i in np.where(zero_mask)[0]:
        # Find the nearest preceding non-zero value
        prev_indices = nonzero_indices[nonzero_indices < i]
        next_indices = nonzero_indices[nonzero_indices > i]
        
        if len(prev_indices) > 0 and len(next_indices) > 0:
            # Both preceding and following non-zero values exist, take average
            prev_val = arr[prev_indices[-1]]
            next_val = arr[next_indices[0]]
            arr[i] = (prev_val + next_val) / 2
        elif len(prev_indices) > 0:
            # Only preceding non-zero value exists (zero is at the end)
            # Use the last non-zero value or extrapolate based on trend
            if len(prev_indices) >= 2:
                # If we have at least 2 previous values, extrapolate the trend
                val1 = arr[prev_indices[-2]]
                val2 = arr[prev_indices[-1]]
                # Simple linear extrapolation
                trend = val2 - val1
                arr[i] = max(0.001, val2 + trend)  # Ensure positive value
            else:
                # Only one previous value, use it directly
                arr[i] = arr[prev_indices[-1]]
        elif len(next_indices) > 0:
            # Only following non-zero value exists (zero is at the beginning)
            # Use the first non-zero value or extrapolate based on trend
            if len(next_indices) >= 2:
                # If we have at least 2 following values, extrapolate the trend
                val1 = arr[next_indices[0]]
                val2 = arr[next_indices[1]]
                # Simple linear extrapolation backwards
                trend = val2 - val1
                arr[i] = max(0.001, val1 - trend)  # Ensure positive value
            else:
                # Only one following value, use it directly
                arr[i] = arr[next_indices[0]]
        else:
            # Should not reach here theoretically, but just in case
            arr[i] = 0.001
    
    return arr

def clean_tracked_data(input_file, output_file):
    """
    Clean tracked data in NetCDF file
    Replace zero values with interpolated values handling edge cases
    Data structure: tracked (location, timestamp) - shape (83, 2161)
    """
    print(f"Loading data from {input_file}...")
    
    # Load data
    ds = xr.open_dataset(input_file)
    
    # Get tracked data and preserve original structure
    tracked_var = ds['tracked']
    print(f"Original tracked dims: {tracked_var.dims}")
    print(f"Original tracked shape: {tracked_var.shape}")
    
    tracked = tracked_var.values  # shape: (location, timestamp) = (83, 2161)
    
    # Count original zero values
    zero_count_before = np.sum(tracked == 0)
    total_count = tracked.size
    print(f"Zero values before cleaning: {zero_count_before}/{total_count} ({zero_count_before/total_count*100:.2f}%)")
    
    # Clean each location's time series
    n_locations, n_timestamps = tracked.shape
    cleaned_tracked = tracked.copy()
    
    print("Cleaning tracked data...")
    for loc_idx in range(n_locations):
        if loc_idx % 10 == 0:
            print(f"  Processing location {loc_idx}/{n_locations}")
        
        # Get time series for this location: tracked[location, :]
        time_series = tracked[loc_idx, :]  # shape: (2161,)
        cleaned_series = interpolate_zeros_1d(time_series)
        cleaned_tracked[loc_idx, :] = cleaned_series
    
    # Count zero values after cleaning
    zero_count_after = np.sum(cleaned_tracked == 0)
    print(f"Zero values after cleaning: {zero_count_after}/{total_count} ({zero_count_after/total_count*100:.2f}%)")
    print(f"Cleaned {zero_count_before - zero_count_after} zero values")
    
    # Create new dataset with proper structure
    ds_cleaned = ds.copy(deep=True)
    
    # Update the tracked variable with cleaned data, preserving original dimensions and coordinates
    ds_cleaned['tracked'] = xr.DataArray(
        cleaned_tracked,
        dims=tracked_var.dims,  # ('location', 'timestamp')
        coords=tracked_var.coords,
        attrs=tracked_var.attrs
    )
    
    # Save cleaned data
    print(f"Saving cleaned data to {output_file}...")
    ds_cleaned.to_netcdf(output_file)
    
    # Close datasets
    ds.close()
    ds_cleaned.close()
    
    print("Data cleaning completed!")
    
    return zero_count_before, zero_count_after

def analyze_tracked_data(file_path):
    """
    Analyze statistical information of tracked data
    Data structure: tracked (location, timestamp)
    """
    print(f"\nAnalyzing {file_path}...")
    
    ds = xr.open_dataset(file_path)
    tracked = ds['tracked'].values  # shape: (location, timestamp)
    
    print(f"Shape: {tracked.shape}")
    print(f"Total values: {tracked.size}")
    print(f"Zero values: {np.sum(tracked == 0)} ({np.sum(tracked == 0)/tracked.size*100:.2f}%)")
    print(f"Min value: {np.min(tracked)}")
    print(f"Max value: {np.max(tracked)}")
    print(f"Mean value: {np.mean(tracked):.4f}")
    print(f"Median value: {np.median(tracked):.4f}")
    
    # Analyze zero values per location
    # tracked[location, timestamp], so axis=1 for timestamp dimension
    zero_counts_per_location = np.sum(tracked == 0, axis=1)  # sum over timestamp
    print(f"Locations with all zeros: {np.sum(zero_counts_per_location == tracked.shape[1])}")
    print(f"Locations with some zeros: {np.sum(zero_counts_per_location > 0)}")
    print(f"Locations with no zeros: {np.sum(zero_counts_per_location == 0)}")
    
    # Analyze edge cases (first and last timestamps)
    first_zeros = np.sum(tracked[:, 0] == 0)  # first timestamp for all locations
    last_zeros = np.sum(tracked[:, -1] == 0)  # last timestamp for all locations
    print(f"Locations with zero at first timestamp: {first_zeros}")
    print(f"Locations with zero at last timestamp: {last_zeros}")
    
    # Show some statistics per location
    print(f"\nPer-location zero statistics:")
    print(f"  Min zeros per location: {np.min(zero_counts_per_location)}")
    print(f"  Max zeros per location: {np.max(zero_counts_per_location)}")
    print(f"  Mean zeros per location: {np.mean(zero_counts_per_location):.2f}")
    
    ds.close()

if __name__ == "__main__":
    # Set file paths using SPLIT_DIR
    input_file = Path(SPLIT_DIR) / "train.nc"
    output_file = Path(SPLIT_DIR) / "train_cleaned.nc"
    
    # Check if input file exists
    if not input_file.exists():
        print(f"Input file {input_file} not found!")
        exit(1)
    
    # Analyze original data
    analyze_tracked_data(str(input_file))
    
    # Clean data
    zero_before, zero_after = clean_tracked_data(str(input_file), str(output_file))
    
    if zero_before is not None and zero_after is not None:
        # Analyze cleaned data
        analyze_tracked_data(str(output_file))
        
        print(f"\nSuccessfully cleaned {zero_before - zero_after} zero values!")
        print(f"Cleaned data saved to: {output_file}")
