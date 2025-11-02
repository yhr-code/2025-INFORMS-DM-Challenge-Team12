# -*- coding: utf-8 -*-
"""
train_sarimax_enhanced.py
SARIMAX model with tracked, time embeddings, lagged features, and weather variables - Fixed version
"""

import os
import logging
import numpy as np
import pandas as pd
import xarray as xr
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import StandardScaler
import warnings
from pathlib import Path
import sys

# Add code path
current_working_dir = Path.cwd()
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))

from utils.config import weather_feature_names_final
from utils.data_loading import open_ds, extract_arrays
from utils.dataset import build_time_encoding

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Ignore warnings from statsmodels
warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
warnings.filterwarnings('ignore', category=FutureWarning, module='statsmodels')
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')

# Configuration Parameters
SPLIT_DIR = "data/"
OUT_DIR = "results/sarimax_enhanced_1"
SARIMAX_ORDER = (1, 0, 1)
MIN_SAMPLES = 30
LAG_FEATURES = [1, 2, 3, 6, 12, 24]
USE_SIMPLIFIED_FEATURES = True


def setup_output_dir():
    """Create output directory"""
    os.makedirs(OUT_DIR, exist_ok=True)
    logger.info(f"Output directory created: {OUT_DIR}")


class FeatureProcessor:
    """Feature processor to ensure feature consistency between training and prediction"""
    
    def __init__(self):
        self.scaler = None
        self.selected_features = None
        self.n_features = None
    
    def fit_transform(self, X):
        """Fit and transform features"""
        X = np.asarray(X, dtype=float)
        
        if X.shape[1] == 0:
            self.n_features = 0
            self.selected_features = []
            return X
        
        # 1. Remove constant columns
        non_constant_cols = []
        for i in range(X.shape[1]):
            if not np.allclose(X[:, i], X[0, i], atol=1e-8):
                non_constant_cols.append(i)
        
        if len(non_constant_cols) == 0:
            logger.warning("All exogenous variables are constant")
            self.n_features = 0
            self.selected_features = []
            return np.empty((X.shape[0], 0))
        
        X_filtered = X[:, non_constant_cols]
        
        # 2. Remove highly correlated features
        selected_cols = list(range(X_filtered.shape[1]))
        if X_filtered.shape[1] > 1:
            corr_matrix = np.corrcoef(X_filtered.T)
            high_corr_pairs = np.where((np.abs(corr_matrix) > 0.95) & (corr_matrix != 1.0))
            
            if len(high_corr_pairs[0]) > 0:
                to_remove = set()
                for i, j in zip(high_corr_pairs[0], high_corr_pairs[1]):
                    if i not in to_remove:
                        to_remove.add(j)
                
                selected_cols = [i for i in range(X_filtered.shape[1]) if i not in to_remove]
                logger.debug(f"Removed {len(to_remove)} highly correlated features")
        
        if len(selected_cols) == 0:
            self.n_features = 0
            self.selected_features = []
            return np.empty((X.shape[0], 0))
        
        X_selected = X_filtered[:, selected_cols]
        
        # 3. Standardize
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_selected)
        
        # Save feature selection information
        self.selected_features = [non_constant_cols[i] for i in selected_cols]
        self.n_features = len(self.selected_features)
        
        return X_scaled
    
    def transform(self, X):
        """Transform features (for prediction)"""
        X = np.asarray(X, dtype=float)
        
        if self.n_features == 0:
            return np.empty((X.shape[0], 0))
        
        if X.shape[1] != len(self.selected_features):
            # If the original feature count doesn't match, try to adjust
            if X.shape[1] < max(self.selected_features) + 1:
                logger.error(f"Insufficient features for prediction: expected {max(self.selected_features) + 1}, got {X.shape[1]}")
                return np.empty((X.shape[0], 0))
        
        # Select the same features
        try:
            X_selected = X[:, self.selected_features]
            X_scaled = self.scaler.transform(X_selected)
            return X_scaled
        except Exception as e:
            logger.error(f"Feature transformation failed: {e}")
            return np.empty((X.shape[0], 0))


def build_simplified_exogenous_features(outages, tracked, weather, timestamps, county_idx):
    """Build simplified exogenous feature matrix"""
    T = len(timestamps)
    features = []
    
    # 1. tracked variable
    tracked_county = tracked[:, county_idx]
    features.append(tracked_county.reshape(-1, 1))
    
    # 2. Simplified time embeddings - use only the first 2 features
    time_enc, _ = build_time_encoding(timestamps)
    features.append(time_enc[:, :2])
    
    # 3. Key lag features
    outages_county = outages[:, county_idx]
    key_lags = [1, 24]
    for lag in key_lags:
        lagged = np.zeros(T)
        if T > lag:
            lagged[lag:] = outages_county[:-lag]
        features.append(lagged.reshape(-1, 1))
    
    # 4. Lagged features for tracked
    for lag in key_lags:
        lagged = np.zeros(T)
        if T > lag:
            lagged[lag:] = tracked_county[:-lag]
        features.append(lagged.reshape(-1, 1))
    
    # 5. Select most important weather features (top 10)
    n_weather_features = min(10, weather.shape[2])
    weather_county = weather[:, county_idx, :n_weather_features]
    features.append(weather_county)
    
    # 6. Lags for important weather features
    for weather_idx in range(min(3, n_weather_features)):
        for lag in [1, 6]:
            lagged = np.zeros(T)
            if T > lag:
                lagged[lag:] = weather[:-lag, county_idx, weather_idx]
            features.append(lagged.reshape(-1, 1))
    
    exog = np.concatenate(features, axis=1)
    return exog


def build_forecast_exog_simplified(last_window_outages, last_window_tracked, last_window_weather, 
                                 last_window_timestamps, forecast_steps, county_idx):
    """Build simplified exogenous variables for the forecast period"""
    features = []
    
    # 1. tracked
    last_tracked = last_window_tracked[-1, county_idx]
    tracked_forecast = np.full(forecast_steps, last_tracked)
    features.append(tracked_forecast.reshape(-1, 1))
    
    # 2. Time embeddings - first 2 features
    last_ts = last_window_timestamps[-1]
    future_timestamps = pd.date_range(
        start=pd.to_datetime(last_ts) + pd.Timedelta(hours=1),
        periods=forecast_steps,
        freq='h'  # Fix: use lowercase 'h'
    )
    time_enc, _ = build_time_encoding(future_timestamps.values)
    features.append(time_enc[:, :2])
    
    # 3. Lag features
    outages_county = last_window_outages[:, county_idx]
    tracked_county = last_window_tracked[:, county_idx]
    
    key_lags = [1, 24]
    for lag in key_lags:
        if len(outages_county) >= lag:
            lag_val = outages_county[-lag]
        else:
            lag_val = 0.0
        features.append(np.full(forecast_steps, lag_val).reshape(-1, 1))
    
    for lag in key_lags:
        if len(tracked_county) >= lag:
            lag_val = tracked_county[-lag]
        else:
            lag_val = 0.0
        features.append(np.full(forecast_steps, lag_val).reshape(-1, 1))
    
    # 4. Weather variables - top 10 features
    n_weather_features = min(10, last_window_weather.shape[2])
    last_weather = last_window_weather[-1, county_idx, :n_weather_features]
    weather_forecast = np.tile(last_weather, (forecast_steps, 1))
    features.append(weather_forecast)
    
    # 5. Lagged weather features
    for weather_idx in range(min(3, n_weather_features)):
        for lag in [1, 6]:
            if len(last_window_weather) >= lag:
                lag_val = last_window_weather[-lag, county_idx, weather_idx]
            else:
                lag_val = 0.0
            features.append(np.full(forecast_steps, lag_val).reshape(-1, 1))
    
    forecast_exog = np.concatenate(features, axis=1)
    return forecast_exog


def safe_fit_arima_with_exog(y, exog, order=(1,0,1)):
    """Use ARIMA model as a fallback"""
    try:
        if exog.shape[1] == 0:
            model = ARIMA(y, order=order)
        else:
            model = ARIMA(y, exog=exog, order=order)
        res = model.fit()
        return res
    except Exception as e:
        logger.warning(f"ARIMA fitting failed: {str(e)}")
        return None


def safe_fit_sarimax_with_exog(y, exog, order=SARIMAX_ORDER):
    """Safely fit SARIMAX model with exogenous variables"""
    y = np.asarray(y, dtype=float).flatten()
    exog = np.asarray(exog, dtype=float)
    
    # Basic checks
    if len(y) < MIN_SAMPLES:
        logger.warning(f"Not enough data points ({len(y)} < {MIN_SAMPLES}), skipping fit")
        return None, None
    
    if np.allclose(y, y[0], atol=1e-8):
        logger.warning("Target variable is a constant series, skipping fit")
        return None, None
    
    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        logger.warning("Target variable contains NaN or Inf, skipping fit")
        return None, None
        
    if np.any(np.isnan(exog)) or np.any(np.isinf(exog)):
        logger.warning("Exogenous variables contain NaN or Inf, skipping fit")
        return None, None
    
    # Check feature count
    if exog.shape[1] > len(y) // 3:
        logger.warning(f"Exogenous feature dimension ({exog.shape[1]}) is high relative to sample size ({len(y)}), may overfit")
    
    try:
        # Use feature processor
        feature_processor = FeatureProcessor()
        exog_processed = feature_processor.fit_transform(exog)
        
        # If no valid exogenous features, use simple ARIMA
        if exog_processed.shape[1] == 0:
            logger.info("No valid exogenous features, using simple ARIMA")
            arima_res = safe_fit_arima_with_exog(y, np.empty((len(y), 0)), order[:3])
            return arima_res, feature_processor
        
        # Try different fitting methods
        methods = ['lbfgs', 'bfgs', 'nm']
        
        for method in methods:
            try:
                model = SARIMAX(
                    y, 
                    exog=exog_processed,
                    order=order, 
                    enforce_stationarity=False, 
                    enforce_invertibility=False
                )
                res = model.fit(disp=False, maxiter=100, method=method)
                
                # Check fit quality
                if hasattr(res, 'llf') and not np.isnan(res.llf):
                    logger.debug(f"Successfully fitted using method {method}")
                    
                    # Check convergence status
                    try:
                        if hasattr(res, 'mle_retvals') and res.mle_retvals is not None:
                            if hasattr(res.mle_retvals, 'converged'):
                                if not res.mle_retvals.converged:
                                    logger.warning("Model did not converge")
                            elif isinstance(res.mle_retvals, dict) and 'converged' in res.mle_retvals:
                                if not res.mle_retvals['converged']:
                                    logger.warning("Model did not converge")
                        elif hasattr(res, 'converged'):
                            if not res.converged:
                                logger.warning("Model did not converge")
                    except Exception as conv_e:
                        logger.debug(f"Error checking convergence status: {conv_e}")
                    
                    return res, feature_processor
                    
            except Exception as method_e:
                logger.debug(f"Method {method} failed: {method_e}")
                continue
        
        # If all SARIMAX methods fail, try ARIMA
        logger.warning("SARIMAX failed, trying ARIMA")
        arima_res = safe_fit_arima_with_exog(y, exog_processed, order[:3])
        return arima_res, feature_processor
        
    except Exception as e:
        logger.warning(f"Model fitting completely failed: {str(e)}")
        return None, None


def load_enhanced_datasets():
    """Load and process all datasets"""
    try:
        # Load training data
        ds_train = open_ds(os.path.join(SPLIT_DIR, "train_cleaned.nc"))
        
        # Extract all features
        all_feat_names = list(map(str, ds_train.feature.values))
        outages, tracked, weather, timestamps, locations, used_feats = extract_arrays(
            ds_train, all_feat_names, weather_feature_names_final
        )
        
        ds_train.close()
        
        # Load test data
        ds_test24 = xr.open_dataset(os.path.join(SPLIT_DIR, "test_24h.nc"))
        ds_test48 = xr.open_dataset(os.path.join(SPLIT_DIR, "test_48h.nc"))
        
        test_24_timestamps = pd.to_datetime(ds_test24.timestamp.values)
        test_48_timestamps = pd.to_datetime(ds_test48.timestamp.values)
        
        ds_test24.close()
        ds_test48.close()
        
        logger.info("Enhanced datasets loaded successfully")
        logger.info(f"Outages data shape: {outages.shape}")
        logger.info(f"Tracked data shape: {tracked.shape}")
        logger.info(f"Weather data shape: {weather.shape}")
        logger.info(f"Number of weather features used: {len(used_feats)}")
        
        return {
            'outages': outages,
            'tracked': tracked,
            'weather': weather,
            'timestamps': timestamps,
            'locations': locations,
            'used_weather_features': used_feats,
            'test_24_timestamps': test_24_timestamps,
            'test_48_timestamps': test_48_timestamps
        }
        
    except Exception as e:
        logger.error(f"Error loading enhanced datasets: {e}")
        raise


def make_enhanced_predictions_for_county(county_idx, county_name, data_dict):
    """Generate enhanced predictions for a single county"""
    logger.debug(f"Processing county: {county_name} (index: {county_idx})")
    
    outages = data_dict['outages']
    tracked = data_dict['tracked']
    weather = data_dict['weather']
    timestamps = data_dict['timestamps']
    ts24 = data_dict['test_24_timestamps']
    ts48 = data_dict['test_48_timestamps']
    
    try:
        # Build exogenous variables for training period
        exog_train = build_simplified_exogenous_features(
            outages, tracked, weather, timestamps, county_idx
        )
        y_train = outages[:, county_idx]
        
        logger.debug(f"County {county_name}: y_train shape={y_train.shape}, exog_train shape={exog_train.shape}")
        
        # Fit model
        res, feature_processor = safe_fit_sarimax_with_exog(y_train, exog_train)
        
        if res is None or feature_processor is None:
            # Use fallback
            fallback_value = max(0.0, np.mean(y_train)) if len(y_train) > 0 else 0.0
            pred24 = np.full(len(ts24), fallback_value, dtype=float)
            pred48 = np.full(len(ts48), fallback_value, dtype=float)
            logger.warning(f"County {county_name} using fallback prediction value: {fallback_value:.4f}")
        else:
            # Build exogenous variables for forecast period
            exog_forecast_48 = build_forecast_exog_simplified(
                outages[-168:], tracked[-168:], weather[-168:], 
                timestamps[-168:], len(ts48), county_idx
            )
            exog_forecast_24 = exog_forecast_48[:len(ts24)]
            
            logger.debug(f"County {county_name}: Forecast exog shape={exog_forecast_48.shape}")
            
            # Transform forecast exog using the same feature processor
            exog_forecast_48_processed = feature_processor.transform(exog_forecast_48)
            exog_forecast_24_processed = feature_processor.transform(exog_forecast_24)
            
            logger.debug(f"County {county_name}: Processed forecast exog shape={exog_forecast_48_processed.shape}")
            
            # Make predictions
            try:
                if exog_forecast_48_processed.shape[1] == 0:
                    pred48 = np.asarray(res.forecast(steps=len(ts48)), dtype=float)
                    pred24 = np.asarray(res.forecast(steps=len(ts24)), dtype=float)
                else:
                    pred48 = np.asarray(res.forecast(steps=len(ts48), exog=exog_forecast_48_processed), dtype=float)
                    pred24 = np.asarray(res.forecast(steps=len(ts24), exog=exog_forecast_24_processed), dtype=float)
                
                # Ensure predictions are non-negative
                pred24 = np.maximum(pred24, 0.0)
                pred48 = np.maximum(pred48, 0.0)
                
                logger.debug(f"County {county_name} prediction complete")
                
            except Exception as pred_e:
                logger.warning(f"County {county_name} prediction failed: {pred_e}, using fallback")
                fallback_value = max(0.0, np.mean(y_train)) if len(y_train) > 0 else 0.0
                pred24 = np.full(len(ts24), fallback_value, dtype=float)
                pred48 = np.full(len(ts48), fallback_value, dtype=float)
        
    except Exception as e:
        logger.error(f"County {county_name} processing failed: {e}")
        # Use zero prediction as final fallback
        pred24 = np.zeros(len(ts24))
        pred48 = np.zeros(len(ts48))
    
    # Create DataFrame
    df24 = pd.DataFrame({
        "timestamp": ts24,
        "location": county_name,
        "pred": pred24
    })
    
    df48 = pd.DataFrame({
        "timestamp": ts48,
        "location": county_name,
        "pred": pred48
    })
    
    return df24, df48


def save_enhanced_predictions(df24, df48):
    """Save enhanced prediction results"""
    feature_type = "simplified" if USE_SIMPLIFIED_FEATURES else "full"
    output_24h = os.path.join(OUT_DIR, f"sarimax_enhanced_{feature_type}_pred_24h.csv")
    output_48h = os.path.join(OUT_DIR, f"sarimax_enhanced_{feature_type}_pred_48h.csv")
    
    df24.to_csv(output_24h, index=False)
    df48.to_csv(output_48h, index=False)
    
    logger.info("Enhanced prediction results saved:")
    logger.info(f"  24h predictions: {output_24h}")
    logger.info(f"  48h predictions: {output_48h}")
    
    # Output statistics
    logger.info(f"24h prediction stats: Mean={df24['pred'].mean():.4f}, "
               f"Std={df24['pred'].std():.4f}, "
               f"Max={df24['pred'].max():.4f}")
    logger.info(f"48h prediction stats: Mean={df48['pred'].mean():.4f}, "
               f"Std={df48['pred'].std():.4f}, "
               f"Max={df48['pred'].max():.4f}")


def main():
    """Main function"""
    feature_type = "simplified" if USE_SIMPLIFIED_FEATURES else "full"
    logger.info(f"Starting enhanced SARIMAX model training and prediction - using {feature_type} features")
    logger.info(f"Using lag features: {LAG_FEATURES}")
    logger.info(f"Number of weather features used: {len(weather_feature_names_final)}")
    
    # Setup output directory
    setup_output_dir()
    
    # Load data
    data_dict = load_enhanced_datasets()
    
    counties = data_dict['locations']
    logger.info(f"Processing {len(counties)} counties")
    
    rows24 = []
    rows48 = []
    
    for i, county in enumerate(counties):
        logger.info(f"Processing progress: {i+1}/{len(counties)} - {county}")
        
        df24, df48 = make_enhanced_predictions_for_county(i, county, data_dict)
        
        rows24.append(df24)
        rows48.append(df48)
    
    # Combine and save results
    logger.info("Combining prediction results...")
    df24_final = pd.concat(rows24, ignore_index=True)
    df48_final = pd.concat(rows48, ignore_index=True)
    
    # Sort by timestamp and location
    df24_final = df24_final.sort_values(["timestamp", "location"]).reset_index(drop=True)
    df48_final = df48_final.sort_values(["timestamp", "location"]).reset_index(drop=True)
    
    save_enhanced_predictions(df24_final, df48_final)
    
    logger.info("Enhanced SARIMAX model training and prediction complete")


if __name__ == "__main__":
    main()