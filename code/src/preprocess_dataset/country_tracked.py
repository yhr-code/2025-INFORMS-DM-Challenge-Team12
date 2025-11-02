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
from scipy import stats
from utils.config import *

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def open_ds(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return xr.open_dataset(path)

SPLIT_DIR = "data/"
JSON_DIR  = "json/"

def clean_data(data, data_type="data"):
    """Clean data by replacing 0 values with average of adjacent non-zero time points"""
    cleaned_data = data.copy()
    
    print(f"=== Data Cleaning Process for {data_type.upper()} ===")
    total_zeros = 0
    total_replacements = 0
    
    for county_idx in range(data.shape[0]):
        county_data = data[county_idx, :]
        county_cleaned = county_data.copy()
        
        # Find zero values
        zero_indices = np.where(county_data == 0)[0]
        zero_count = len(zero_indices)
        total_zeros += zero_count
        
        if zero_count > 0:
            replacements_made = 0
            replacement_details = []
            
            for zero_idx in zero_indices:
                # Find previous non-zero value (search backwards)
                prev_val = None
                prev_idx = None
                for i in range(zero_idx - 1, -1, -1):
                    if county_cleaned[i] != 0:
                        prev_val = county_cleaned[i]
                        prev_idx = i
                        break
                
                # Find next non-zero value (search forwards)
                next_val = None
                next_idx = None
                for i in range(zero_idx + 1, len(county_cleaned)):
                    if county_data[i] != 0:  # Use original data to avoid already replaced values
                        next_val = county_data[i]
                        next_idx = i
                        break
                
                # Calculate replacement value
                replacement_val = None
                replacement_method = None
                
                if prev_val is not None and next_val is not None:
                    # Use average of previous and next values
                    replacement_val = round((prev_val + next_val) / 2)
                    replacement_method = f"avg_of_t{prev_idx}_and_t{next_idx}"
                elif prev_val is not None:
                    # Only previous value available (zero is at the end or no future non-zero)
                    replacement_val = round(prev_val)
                    replacement_method = f"prev_value_t{prev_idx}"
                elif next_val is not None:
                    # Only next value available (zero is at the beginning or no past non-zero)
                    replacement_val = round(next_val)
                    replacement_method = f"next_value_t{next_idx}"
                else:
                    # No adjacent non-zero values found (entire series is zeros - shouldn't happen)
                    # Use overall mean of non-zero values for this county as fallback
                    non_zero_values = county_data[county_data != 0]
                    if len(non_zero_values) > 0:
                        replacement_val = round(np.mean(non_zero_values))
                        replacement_method = "county_mean_fallback"
                    else:
                        replacement_val = 0  # Ultimate fallback
                        replacement_method = "zero_fallback"
                
                if replacement_val is not None:
                    county_cleaned[zero_idx] = replacement_val
                    replacements_made += 1
                    
                    # Store replacement details for first few examples
                    if len(replacement_details) < 5:
                        replacement_details.append({
                            "time_index": int(zero_idx),
                            "original_value": 0.0,
                            "replaced_value": float(replacement_val),
                            "method": replacement_method,
                            "prev_value": float(prev_val) if prev_val is not None else None,
                            "next_value": float(next_val) if next_val is not None else None,
                            "prev_distance": int(zero_idx - prev_idx) if prev_idx is not None else None,
                            "next_distance": int(next_idx - zero_idx) if next_idx is not None else None
                        })
            
            # Update the cleaned data
            cleaned_data[county_idx, :] = county_cleaned
            total_replacements += replacements_made
            
            # Show detailed replacement info
            print(f"County {county_idx+1}: Found {zero_count} zeros, "
                  f"successfully replaced {replacements_made}")
            
            # Show first few replacement examples
            for detail in replacement_details[:3]:
                method_desc = detail['method']
                if detail['prev_value'] and detail['next_value']:
                    print(f"  t{detail['time_index']}: 0 → {detail['replaced_value']} "
                          f"(avg of {detail['prev_value']} and {detail['next_value']}, "
                          f"distances: -{detail['prev_distance']}/+{detail['next_distance']})")
                elif detail['prev_value']:
                    print(f"  t{detail['time_index']}: 0 → {detail['replaced_value']} "
                          f"(from prev {detail['prev_value']}, distance: -{detail['prev_distance']})")
                elif detail['next_value']:
                    print(f"  t{detail['time_index']}: 0 → {detail['replaced_value']} "
                          f"(from next {detail['next_value']}, distance: +{detail['next_distance']})")
                else:
                    print(f"  t{detail['time_index']}: 0 → {detail['replaced_value']} "
                          f"({method_desc})")
    
    print(f"Total zeros found in {data_type}: {total_zeros}")
    print(f"Total replacements made in {data_type}: {total_replacements}")
    print(f"Data cleaning for {data_type} completed.\n")
    
    return cleaned_data

def analyze_data_statistics(data, raw_data, data_type="data"):
    """Analyze statistics for any data type (tracked or out)"""
    
    # Store results
    county_stats = []
    all_values = data.flatten()
    
    print(f"=== Detailed statistics for each county ({data_type} - after cleaning) ===")
    for county_idx in range(data.shape[0]):
        county_data = data[county_idx, :]
        
        # Basic statistics
        min_val = float(np.min(county_data))
        max_val = float(np.max(county_data))
        mean_val = float(np.mean(county_data))
        median_val = float(np.median(county_data))
        std_val = float(np.std(county_data))
        
        # Mode calculation
        mode_result = stats.mode(county_data, keepdims=True)
        mode_val = float(mode_result.mode[0])
        mode_count = int(mode_result.count[0])
        
        # Coefficient of variation (relative volatility)
        cv = float(std_val / mean_val if mean_val != 0 else 0)
        
        # Range variation ratio
        range_variation = float((max_val - min_val) / mean_val if mean_val != 0 else 0)
        
        # Percentiles
        q25 = float(np.percentile(county_data, 25))
        q75 = float(np.percentile(county_data, 75))
        q10 = float(np.percentile(county_data, 10))
        q90 = float(np.percentile(county_data, 90))
        
        # Additional metrics
        skewness = float(stats.skew(county_data))
        kurtosis = float(stats.kurtosis(county_data))
        
        # Stability metrics
        stability_score = 1 / (1 + cv)  # Higher score = more stable
        
        # Data cleaning info for this county
        raw_county_data = raw_data[county_idx, :]
        zero_count = int(np.sum(raw_county_data == 0))
        raw_min = float(np.min(raw_county_data))
        
        # Calculate detailed replacement examples
        replacement_examples = []
        if zero_count > 0:
            zero_indices = np.where(raw_county_data == 0)[0]
            for i, zero_idx in enumerate(zero_indices[:3]):  # Show first 3 examples
                # Find what values were used for replacement
                prev_val = None
                next_val = None
                prev_distance = None
                next_distance = None
                
                # Find previous non-zero
                for j in range(zero_idx - 1, -1, -1):
                    if raw_county_data[j] != 0:
                        prev_val = float(raw_county_data[j])
                        prev_distance = zero_idx - j
                        break
                
                # Find next non-zero
                for j in range(zero_idx + 1, len(raw_county_data)):
                    if raw_county_data[j] != 0:
                        next_val = float(raw_county_data[j])
                        next_distance = j - zero_idx
                        break
                
                replacement_examples.append({
                    "time_index": int(zero_idx),
                    "original_value": 0.0,
                    "replaced_value": float(data[county_idx, zero_idx]),
                    "prev_value": prev_val,
                    "next_value": next_val,
                    "prev_distance": prev_distance,
                    "next_distance": next_distance,
                    "replacement_method": "average" if (prev_val and next_val) else ("prev_only" if prev_val else "next_only")
                })
        
        county_stat = {
            "county_id": county_idx + 1,
            "data_type": data_type,
            "data_cleaning_info": {
                "zeros_found": zero_count,
                "zeros_replaced": zero_count > 0,
                "original_min": raw_min,
                "cleaned_min": min_val,
                "cleaning_method": "enhanced_adjacent_average_rounded",
                "replacement_examples": replacement_examples
            },
            "basic_stats": {
                "min": min_val,
                "max": max_val,
                "mean": mean_val,
                "median": median_val,
                "std": std_val,
                "range": max_val - min_val
            },
            "distribution_stats": {
                "mode": mode_val,
                "mode_frequency": mode_count,
                "q10": q10,
                "q25": q25,
                "q75": q75,
                "q90": q90,
                "iqr": q75 - q25,
                "skewness": skewness,
                "kurtosis": kurtosis
            },
            "volatility_metrics": {
                "coefficient_of_variation": cv,
                "range_variation_ratio": range_variation,
                "stability_score": stability_score
            },
            "scale_category": get_scale_category(mean_val),
            "volatility_category": get_volatility_category(cv)
        }
        
        county_stats.append(county_stat)
        
        cleaning_info = f" [Cleaned: {zero_count} zeros]" if zero_count > 0 else ""
        print(f"County {county_idx+1:2d}: "
              f"min={min_val:8.0f}, max={max_val:8.0f}, "
              f"mean={mean_val:8.1f}, median={median_val:8.1f}, "
              f"CV={cv:.3f}{cleaning_info}")
    
    return county_stats, all_values

def analyze_combined_statistics():
    """Analyze both tracked and out statistics for 83 counties with enhanced data cleaning"""
    
    # Load train dataset
    ds_train = open_ds(os.path.join(SPLIT_DIR, "train.nc"))
    print("=== Analyzing TRACKED and OUT statistics for 83 counties ===")
    
    # Get tracked and out data: shape should be (counties, timestamps)
    raw_tracked_data = ds_train['tracked'].values  # Shape: (83, 2161)
    raw_out_data = ds_train['out'].values          # Shape: (83, 2161)
    
    print(f"Raw data dimensions: {raw_tracked_data.shape}")
    print(f"Number of counties: {raw_tracked_data.shape[0]}")
    print(f"Number of timestamps: {raw_tracked_data.shape[1]}")
    print()
    
    # Clean both datasets
    tracked_data = clean_data(raw_tracked_data, "tracked")
    out_data = clean_data(raw_out_data, "out")
    
    # Analyze both datasets
    tracked_stats, tracked_all_values = analyze_data_statistics(tracked_data, raw_tracked_data, "tracked")
    out_stats, out_all_values = analyze_data_statistics(out_data, raw_out_data, "out")
    
    # Calculate cross-dataset statistics (tracked vs out relationships)
    print("=== TRACKED vs OUT Relationship Analysis ===")
    relationship_stats = []
    
    for county_idx in range(tracked_data.shape[0]):
        county_tracked = tracked_data[county_idx, :]
        county_out = out_data[county_idx, :]
        
        # Calculate correlation between tracked and out for this county
        correlation = float(np.corrcoef(county_tracked, county_out)[0, 1])
        
        # Calculate ratio statistics
        # Avoid division by zero
        ratios = []
        for t, o in zip(county_tracked, county_out):
            if t > 0:  # Only calculate ratio when tracked > 0
                ratios.append(o / t)
        
        if len(ratios) > 0:
            mean_ratio = float(np.mean(ratios))
            std_ratio = float(np.std(ratios))
            median_ratio = float(np.median(ratios))
        else:
            mean_ratio = std_ratio = median_ratio = 0.0
        
        # Calculate difference statistics
        differences = county_out - county_tracked
        mean_diff = float(np.mean(differences))
        std_diff = float(np.std(differences))
        
        relationship_stat = {
            "county_id": county_idx + 1,
            "tracked_mean": float(np.mean(county_tracked)),
            "out_mean": float(np.mean(county_out)),
            "correlation": correlation,
            "ratio_stats": {
                "mean_out_to_tracked_ratio": mean_ratio,
                "median_out_to_tracked_ratio": median_ratio,
                "std_out_to_tracked_ratio": std_ratio
            },
            "difference_stats": {
                "mean_difference": mean_diff,  # out - tracked
                "std_difference": std_diff,
                "abs_mean_difference": float(np.mean(np.abs(differences)))
            }
        }
        
        relationship_stats.append(relationship_stat)
        
        print(f"County {county_idx+1:2d}: "
              f"Tracked={np.mean(county_tracked):8.1f}, "
              f"Out={np.mean(county_out):8.1f}, "
              f"Corr={correlation:.3f}, "
              f"Ratio={mean_ratio:.3f}")
    
    # Calculate global summaries for both datasets
    def create_global_summary(data, raw_data, stats, all_values, data_type):
        df_stats = pd.DataFrame([{
            'min': stat['basic_stats']['min'],
            'max': stat['basic_stats']['max'],
            'mean': stat['basic_stats']['mean'],
            'median': stat['basic_stats']['median'],
            'cv': stat['volatility_metrics']['coefficient_of_variation'],
            'range_variation': stat['volatility_metrics']['range_variation_ratio'],
            'stability_score': stat['volatility_metrics']['stability_score'],
            'zeros_found': stat['data_cleaning_info']['zeros_found']
        } for stat in stats])
        
        total_zeros_cleaned = int(df_stats['zeros_found'].sum())
        counties_with_zeros = int((df_stats['zeros_found'] > 0).sum())
        
        return {
            "analysis_metadata": {
                "data_type": data_type,
                "total_counties": int(data.shape[0]),
                "total_timestamps": int(data.shape[1]),
                "total_data_points": int(data.size),
                "analysis_date": pd.Timestamp.now().isoformat(),
                "data_cleaning_applied": True
            },
            "data_cleaning_summary": {
                "cleaning_method": "enhanced_adjacent_average_rounded",
                "total_zeros_found": total_zeros_cleaned,
                "counties_with_zeros": counties_with_zeros,
                "counties_cleaned_pct": float(counties_with_zeros / data.shape[0] * 100),
                "zero_data_points_pct": float(total_zeros_cleaned / data.size * 100),
                "cleaning_description": "Zeros replaced with rounded average of nearest non-zero values, with extended search for non-zero neighbors"
            },
            "global_extremes": {
                "absolute_min": float(np.min(all_values)),
                "absolute_max": float(np.max(all_values)),
                "absolute_range": float(np.max(all_values) - np.min(all_values)),
                "global_mean": float(np.mean(all_values)),
                "global_median": float(np.median(all_values)),
                "global_std": float(np.std(all_values))
            },
            "county_means_distribution": {
                "min_county_mean": float(df_stats['mean'].min()),
                "max_county_mean": float(df_stats['mean'].max()),
                "average_of_means": float(df_stats['mean'].mean()),
                "median_of_means": float(df_stats['mean'].median()),
                "std_of_means": float(df_stats['mean'].std()),
                "range_of_means": float(df_stats['mean'].max() - df_stats['mean'].min())
            },
            "volatility_analysis": {
                "min_cv": float(df_stats['cv'].min()),
                "max_cv": float(df_stats['cv'].max()),
                "average_cv": float(df_stats['cv'].mean()),
                "median_cv": float(df_stats['cv'].median()),
                "most_stable_county": int(df_stats['cv'].idxmin() + 1),
                "least_stable_county": int(df_stats['cv'].idxmax() + 1),
                "high_volatility_counties": int((df_stats['cv'] > 0.1).sum()),
                "low_volatility_counties": int((df_stats['cv'] < 0.05).sum())
            },
            "scale_distribution": calculate_scale_distribution(stats),
            "volatility_distribution": calculate_volatility_distribution(stats),
            "correlations": {
                "mean_vs_volatility": float(np.corrcoef(df_stats['mean'], df_stats['cv'])[0,1]),
                "mean_vs_stability": float(np.corrcoef(df_stats['mean'], df_stats['stability_score'])[0,1])
            }
        }
    
    tracked_global_summary = create_global_summary(tracked_data, raw_tracked_data, tracked_stats, tracked_all_values, "tracked")
    out_global_summary = create_global_summary(out_data, raw_out_data, out_stats, out_all_values, "out")
    
    # Create cross-dataset relationship summary
    df_relationship = pd.DataFrame(relationship_stats)
    
    cross_dataset_summary = {
        "analysis_metadata": {
            "analysis_type": "cross_dataset_relationship",
            "datasets_compared": ["tracked", "out"],
            "total_counties": len(relationship_stats),
            "analysis_date": pd.Timestamp.now().isoformat()
        },
        "correlation_analysis": {
            "mean_correlation": float(df_relationship['correlation'].mean()),
            "median_correlation": float(df_relationship['correlation'].median()),
            "min_correlation": float(df_relationship['correlation'].min()),
            "max_correlation": float(df_relationship['correlation'].max()),
            "std_correlation": float(df_relationship['correlation'].std()),
            "positive_correlations": int((df_relationship['correlation'] > 0).sum()),
            "negative_correlations": int((df_relationship['correlation'] < 0).sum()),
            "strong_correlations": int((df_relationship['correlation'].abs() > 0.7).sum())
        },
        "ratio_analysis": {
            "mean_out_to_tracked_ratio": float(df_relationship['ratio_stats'].apply(lambda x: x['mean_out_to_tracked_ratio']).mean()),
            "median_out_to_tracked_ratio": float(df_relationship['ratio_stats'].apply(lambda x: x['median_out_to_tracked_ratio']).median()),
            "ratio_variability": float(df_relationship['ratio_stats'].apply(lambda x: x['std_out_to_tracked_ratio']).mean())
        },
        "difference_analysis": {
            "mean_absolute_difference": float(df_relationship['difference_stats'].apply(lambda x: x['abs_mean_difference']).mean()),
            "counties_where_out_higher": int((df_relationship['difference_stats'].apply(lambda x: x['mean_difference']) > 0).sum()),
            "counties_where_tracked_higher": int((df_relationship['difference_stats'].apply(lambda x: x['mean_difference']) < 0).sum())
        }
    }
    
    # Save all results
    # County-level statistics for tracked (83 lines)
    with open(JSON_DIR + 'county_tracked_statistics_cleaned.jsonl', 'w', encoding='utf-8') as f:
        for stat in tracked_stats:
            f.write(json.dumps(stat, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    # County-level statistics for out (83 lines)
    with open(JSON_DIR + 'county_out_statistics_cleaned.jsonl', 'w', encoding='utf-8') as f:
        for stat in out_stats:
            f.write(json.dumps(stat, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    # Cross-dataset relationships (83 lines)
    with open(JSON_DIR + 'county_tracked_out_relationships.jsonl', 'w', encoding='utf-8') as f:
        for stat in relationship_stats:
            f.write(json.dumps(stat, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    # Global summaries (1 line each)
    with open(JSON_DIR + 'global_tracked_summary_cleaned.jsonl', 'w', encoding='utf-8') as f:
        f.write(json.dumps(tracked_global_summary, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    with open(JSON_DIR + 'global_out_summary_cleaned.jsonl', 'w', encoding='utf-8') as f:
        f.write(json.dumps(out_global_summary, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    with open(JSON_DIR + 'global_tracked_out_relationship_summary.jsonl', 'w', encoding='utf-8') as f:
        f.write(json.dumps(cross_dataset_summary, ensure_ascii=False, cls=NumpyEncoder) + '\n')
    
    # Print summaries
    print(f"\n" + "="*80)
    print("=== TRACKED DATA SUMMARY (After Enhanced Data Cleaning) ===")
    print_summary(tracked_global_summary, "TRACKED")
    
    print(f"\n" + "="*80)
    print("=== OUT DATA SUMMARY (After Enhanced Data Cleaning) ===")
    print_summary(out_global_summary, "OUT")
    
    print(f"\n" + "="*80)
    print("=== TRACKED vs OUT RELATIONSHIP SUMMARY ===")
    print(f"Mean correlation: {cross_dataset_summary['correlation_analysis']['mean_correlation']:.4f}")
    print(f"Correlation range: {cross_dataset_summary['correlation_analysis']['min_correlation']:.4f} - {cross_dataset_summary['correlation_analysis']['max_correlation']:.4f}")
    print(f"Strong correlations (|r| > 0.7): {cross_dataset_summary['correlation_analysis']['strong_correlations']} counties")
    print(f"Mean out/tracked ratio: {cross_dataset_summary['ratio_analysis']['mean_out_to_tracked_ratio']:.4f}")
    print(f"Counties where out > tracked: {cross_dataset_summary['difference_analysis']['counties_where_out_higher']}")
    print(f"Counties where tracked > out: {cross_dataset_summary['difference_analysis']['counties_where_tracked_higher']}")
    
    print(f"\n" + "="*80)
    print("=== FILES SAVED ===")
    print(f"County-level files (83 lines each):")
    print(f"  - county_tracked_statistics_cleaned.jsonl")
    print(f"  - county_out_statistics_cleaned.jsonl") 
    print(f"  - county_tracked_out_relationships.jsonl")
    print(f"Global summary files (1 line each):")
    print(f"  - global_tracked_summary_cleaned.jsonl")
    print(f"  - global_out_summary_cleaned.jsonl")
    print(f"  - global_tracked_out_relationship_summary.jsonl")
    print("="*80)
    
    return tracked_stats, out_stats, relationship_stats

def print_summary(global_summary, data_type):
    """Print formatted summary for a dataset"""
    total_zeros = global_summary['data_cleaning_summary']['total_zeros_found']
    counties_with_zeros = global_summary['data_cleaning_summary']['counties_with_zeros']
    
    print(f"Total counties analyzed: {global_summary['analysis_metadata']['total_counties']}")
    print(f"Cleaning method: Enhanced adjacent average (rounded)")
    print(f"Data cleaning: {total_zeros} zeros found in {counties_with_zeros} counties")
    print(f"Zero data percentage: {global_summary['data_cleaning_summary']['zero_data_points_pct']:.3f}%")
    print(f"Absolute value range: {global_summary['global_extremes']['absolute_min']:,.0f} - {global_summary['global_extremes']['absolute_max']:,.0f}")
    print(f"County means range: {global_summary['county_means_distribution']['min_county_mean']:,.1f} - {global_summary['county_means_distribution']['max_county_mean']:,.1f}")
    print(f"Volatility (CV) range: {global_summary['volatility_analysis']['min_cv']:.4f} - {global_summary['volatility_analysis']['max_cv']:.4f}")
    print(f"Most stable county: #{global_summary['volatility_analysis']['most_stable_county']}")
    print(f"Least stable county: #{global_summary['volatility_analysis']['least_stable_county']}")
    
    print(f"\nScale distribution:")
    for category, count in global_summary['scale_distribution'].items():
        print(f"  {category}: {count} counties")
    
    print(f"\nVolatility distribution:")
    for category, count in global_summary['volatility_distribution'].items():
        print(f"  {category}: {count} counties")

def get_scale_category(mean_val):
    """Categorize county by user scale"""
    if mean_val < 1000:
        return "small_scale_lt1k"
    elif mean_val < 5000:
        return "medium_small_1k_5k"
    elif mean_val < 20000:
        return "medium_5k_20k"
    else:
        return "large_scale_gt20k"

def get_volatility_category(cv):
    """Categorize county by volatility"""
    if cv < 0.05:
        return "very_stable"
    elif cv < 0.1:
        return "stable"
    elif cv < 0.2:
        return "moderate_volatility"
    else:
        return "high_volatility"

def calculate_scale_distribution(county_stats):
    """Calculate distribution by scale categories"""
    scale_counts = {}
    for stat in county_stats:
        category = stat['scale_category']
        scale_counts[category] = scale_counts.get(category, 0) + 1
    return scale_counts

def calculate_volatility_distribution(county_stats):
    """Calculate distribution by volatility categories"""
    vol_counts = {}
    for stat in county_stats:
        category = stat['volatility_category']
        vol_counts[category] = vol_counts.get(category, 0) + 1
    return vol_counts

def main():
    analyze_combined_statistics()

if __name__ == "__main__":
    main()
