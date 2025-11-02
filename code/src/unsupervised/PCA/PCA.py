import xarray as xr
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
import joblib
import sys
import os
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D
import warnings

# Set English font and suppress warnings
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

current_working_dir = Path.cwd()  # /workspace/ye/competition
code_dir = current_working_dir / "code"
sys.path.insert(0, str(code_dir))

from utils.data_loading import open_ds, extract_arrays
from utils.config import weather_feature_names_cleaned, michigan_counties

DATA_DIR = "data/"
PCA_DIR = "code/src/unsupervised/PCA/"

# Load data
ds = open_ds(DATA_DIR+'train_cleaned.nc')
y, weather, tracked, ts, locs, feat_names = extract_arrays(ds, selected_features=weather_feature_names_cleaned)

print(f"Original data shapes:")
print(f"  y (outages): {y.shape}")
print(f"  weather: {weather.shape}")  # (T, L, F)
print(f"  feature names: {feat_names}")
print(f"  time points: {len(ts)}")
print(f"  locations: {len(locs)}")
print(f"  location FIPS: {locs}")

# Create county name list using Michigan county mapping
county_names = []
for fips in locs:
    print(f"Processing FIPS: {fips}")
    if fips in michigan_counties:
        county_names.append(michigan_counties[fips])
    else:
        county_names.append(f"Unknown County {fips}")
        print(f"Warning: FIPS {fips} not found in Michigan counties mapping")

print(f"County names: {county_names[:5]}...")
fips_to_name = dict(zip(locs, county_names))

# PCA on weather data
print("\nStarting PCA on weather data...")

# Reshape weather to (T*L, F) - each spatiotemporal point as a sample
weather_reshaped = weather.reshape(-1, weather.shape[-1])  # (T*L, F)
print(f"Reshaped weather shape: {weather_reshaped.shape}")

# Check missing values
missing_ratio = np.isnan(weather_reshaped).sum() / weather_reshaped.size
print(f"Missing value ratio: {missing_ratio:.4f}")

# Handle missing values
weather_clean = np.nan_to_num(weather_reshaped)

# Standardization
print("Standardizing data...")
scaler = StandardScaler()
weather_scaled = scaler.fit_transform(weather_clean)

# Determine number of components
n_features = weather.shape[-1]
n_components = min(20, n_features)  # No more than original features, max 20
print(f"Original features: {n_features}, PCA components: {n_components}")

# Perform PCA
print("Performing PCA...")
pca = PCA(n_components=n_components)
weather_pca = pca.fit_transform(weather_scaled)

# Reshape back to original spatiotemporal structure (T, L, n_components)
weather_pca_reshaped = weather_pca.reshape(weather.shape[0], weather.shape[1], n_components)

print(f"\nPCA Results:")
print(f"  PCA shape: {weather_pca_reshaped.shape}")
print(f"  Explained variance ratio per component: {pca.explained_variance_ratio_}")
print(f"  Cumulative explained variance ratio: {np.cumsum(pca.explained_variance_ratio_)}")
print(f"  Total explained variance by first {n_components} components: {np.sum(pca.explained_variance_ratio_):.4f}")

# Analyze PC1, PC2, PC3 meanings
print(f"\nAnalyzing PC1, PC2, PC3 components:")
print(f"Feature names: {feat_names}")

def analyze_pc_components(pca, feat_names, n_pcs=3):
    """Analyze principal component meanings"""
    pc_analysis = []
    
    for pc_idx in range(n_pcs):
        print(f"\nPC{pc_idx+1} (Explained variance: {pca.explained_variance_ratio_[pc_idx]:.3f}):")
        
        # Get loadings for this principal component
        loadings = pca.components_[pc_idx]
        
        # Find top 5 features with highest loadings
        top_positive_idx = np.argsort(loadings)[-5:][::-1]  # Top 5 positive loadings
        top_negative_idx = np.argsort(loadings)[:5]         # Top 5 negative loadings
        
        print(f"  Top positive loadings:")
        positive_features = []
        for idx in top_positive_idx:
            print(f"    {feat_names[idx]}: {loadings[idx]:.3f}")
            positive_features.append(f"+{feat_names[idx]}")
        
        print(f"  Top negative loadings:")
        negative_features = []
        for idx in top_negative_idx:
            print(f"    {feat_names[idx]}: {loadings[idx]:.3f}")
            negative_features.append(f"-{feat_names[idx]}")
        
        # Infer meaning
        all_features = [feat_names[idx].lower() for idx in np.argsort(np.abs(loadings))[-3:][::-1]]
        
        interpretation = f"PC{pc_idx+1}: "
        if any('temp' in f or 'temperature' in f for f in all_features):
            interpretation += "Temperature-related pattern"
        elif any('wind' in f for f in all_features):
            interpretation += "Wind-related pattern"
        elif any('precip' in f or 'rain' in f or 'snow' in f for f in all_features):
            interpretation += "Precipitation-related pattern"
        elif any('pressure' in f or 'humid' in f for f in all_features):
            interpretation += "Atmospheric conditions pattern"
        else:
            interpretation += "Composite weather pattern"
        
        pc_analysis.append({
            'component': f'PC{pc_idx+1}',
            'variance_explained': pca.explained_variance_ratio_[pc_idx],
            'interpretation': interpretation,
            'top_positive': positive_features[:3],
            'top_negative': negative_features[:3]
        })
    
    return pc_analysis

pc_interpretations = analyze_pc_components(pca, feat_names)

print(f"\nPrincipal Component Summary:")
for analysis in pc_interpretations:
    print(f"  {analysis['interpretation']} (Explained variance: {analysis['variance_explained']:.3f})")

# Create 5 core analysis plots
plt.figure(figsize=(20, 12))

# 1. 3D scatter plot: PC1-PC2-PC3
ax1 = plt.subplot(2, 3, 1, projection='3d')
sample_size = min(10000, weather_pca.shape[0])
idx = np.random.choice(weather_pca.shape[0], sample_size, replace=False)

scatter = ax1.scatter(weather_pca[idx, 0], weather_pca[idx, 1], weather_pca[idx, 2], 
                     alpha=0.6, s=2, c=weather_pca[idx, 0], cmap='viridis')
ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
ax1.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.3f})')
ax1.set_title('3D Scatter Plot: PC1-PC2-PC3\nMichigan Weather Data Principal Components', fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax1, shrink=0.5)

# 2. Feature loading heatmap: show original feature contributions to PC1-PC3
plt.subplot(2, 3, 2)
pc_loadings = pca.components_[:3].T  # (features, 3_PCs)
im = plt.imshow(pc_loadings, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks([0, 1, 2], ['PC1', 'PC2', 'PC3'])
plt.yticks(range(len(feat_names)), feat_names, fontsize=8)
plt.title('Feature Loading Heatmap\nOriginal Weather Feature Contributions to PCs', fontsize=12, fontweight='bold')
plt.xlabel('Principal Components')
plt.ylabel('Weather Features')

# 3. Variance explanation plot
plt.subplot(2, 3, 3)
cumsum_var = np.cumsum(pca.explained_variance_ratio_)
x_pos = range(1, min(10, len(cumsum_var)) + 1)
bars = plt.bar(x_pos, pca.explained_variance_ratio_[:len(x_pos)], 
               alpha=0.7, color='lightblue', label='Individual Variance')
plt.plot(x_pos, cumsum_var[:len(x_pos)], 'ro-', 
         label='Cumulative Variance', linewidth=2, markersize=6)

# Highlight PC1, PC2, PC3
colors = ['orange', 'green', 'purple']
for i in range(min(3, len(x_pos))):
    bars[i].set_color(colors[i])
    plt.text(i+1, pca.explained_variance_ratio_[i] + 0.01, 
             f'PC{i+1}\n{pca.explained_variance_ratio_[i]:.3f}', 
             ha='center', fontsize=10, fontweight='bold')

plt.axhline(y=0.8, color='r', linestyle='--', alpha=0.7, label='80% Threshold')
plt.xlabel('Principal Component Number')
plt.ylabel('Explained Variance Ratio')
plt.title('Principal Component Variance Analysis\nMichigan Weather Data Dimensionality Reduction', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Box plot of PC1-PC2-PC3 value distributions
plt.subplot(2, 3, 4)
pc_data_sample = weather_pca[idx, :3]  # First 3 PCs of sampled data
# Fix the deprecated 'labels' parameter
box_plot = plt.boxplot([pc_data_sample[:, 0], pc_data_sample[:, 1], pc_data_sample[:, 2]], 
                       tick_labels=['PC1', 'PC2', 'PC3'],  # Use tick_labels instead of labels
                       patch_artist=True)

# Set box plot colors
colors = ['orange', 'lightblue', 'lightgreen']
for patch, color in zip(box_plot['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

plt.ylabel('Principal Component Values')
plt.title('PC1-PC2-PC3 Value Distribution\nMichigan Weather Pattern Variation Range', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)

# 5. Loading bar chart for first 3 principal components
plt.subplot(2, 3, 5)
n_features_show = min(10, len(feat_names))  # Show only first 10 features
x_pos = np.arange(n_features_show)
width = 0.25

plt.bar(x_pos - width, pca.components_[0][:n_features_show], width, 
        label=f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', 
        color='orange', alpha=0.8)
plt.bar(x_pos, pca.components_[1][:n_features_show], width, 
        label=f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', 
        color='blue', alpha=0.8)
plt.bar(x_pos + width, pca.components_[2][:n_features_show], width, 
        label=f'PC3 ({pca.explained_variance_ratio_[2]:.3f})', 
        color='green', alpha=0.8)

plt.xlabel('Weather Features')
plt.ylabel('Loading Values')
plt.title('PC1-PC2-PC3 Feature Loading Comparison\nImportance of Main Weather Factors', fontsize=12, fontweight='bold')
plt.xticks(x_pos, feat_names[:n_features_show], rotation=45, ha='right')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PCA_DIR+'michigan_weather_pca_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Create Michigan county time series plots (with county names)
print("\nCreating Michigan County PC1-PC2-PC3 Time Series Plots...")

n_counties = len(locs)
n_plots_per_page = 4  # 4 counties per page
n_pages = int(np.ceil(n_counties / n_plots_per_page))

for page in range(n_pages):
    fig, axes = plt.subplots(n_plots_per_page, 1, figsize=(20, 24))
    if n_plots_per_page == 1:
        axes = [axes]
    
    for i in range(n_plots_per_page):
        county_idx = page * n_plots_per_page + i
        
        if county_idx >= n_counties:
            axes[i].set_visible(False)
            continue
            
        # Get FIPS and county name
        fips = locs[county_idx]
        county_name = fips_to_name[fips]
        
        # Plot PC1, PC2, PC3 time series
        axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 0], 
                    label=f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', 
                    alpha=0.9, linewidth=2.5, color='orange')
        axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 1], 
                    label=f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', 
                    alpha=0.9, linewidth=2.5, color='blue')
        axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 2], 
                    label=f'PC3 ({pca.explained_variance_ratio_[2]:.3f})', 
                    alpha=0.9, linewidth=2.5, color='green')
        
        axes[i].set_xlabel('Time', fontsize=13)
        axes[i].set_ylabel('Principal Component Values', fontsize=13)
        
        # Use real Michigan county names
        title = f'Michigan Weather Principal Components Time Series\nFIPS: {fips} | {county_name}'
        axes[i].set_title(title, fontsize=15, fontweight='bold')
        
        axes[i].legend(fontsize=12, loc='upper right')
        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(axis='x', rotation=45, labelsize=11)
        axes[i].tick_params(axis='y', labelsize=11)
        
        # Set y-axis range
        y_min = min(weather_pca_reshaped[:, county_idx, 0].min(), 
                   weather_pca_reshaped[:, county_idx, 1].min(),
                   weather_pca_reshaped[:, county_idx, 2].min())
        y_max = max(weather_pca_reshaped[:, county_idx, 0].max(), 
                   weather_pca_reshaped[:, county_idx, 1].max(),
                   weather_pca_reshaped[:, county_idx, 2].max())
        axes[i].set_ylim(y_min * 1.1, y_max * 1.1)
    
    plt.tight_layout()
    plt.savefig(PCA_DIR+f'michigan_pca_timeseries_page_{page+1:02d}.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Saved Michigan time series page {page+1}/{n_pages}")

# Create key counties summary plot
print("\nCreating Michigan Key Counties Summary Plot...")

# Select some important Michigan counties
important_counties_fips = [26163, 26125, 26099, 26081, 26049, 26065, 26161]  # Wayne, Oakland, Macomb, Kent, Genesee, Ingham, Washtenaw
important_counties_idx = []

for fips in important_counties_fips:
    if fips in locs:
        idx = list(locs).index(fips)
        important_counties_idx.append(idx)

# If not enough important counties, randomly select some
if len(important_counties_idx) < 5:
    remaining_idx = [i for i in range(n_counties) if i not in important_counties_idx]
    additional_idx = np.random.choice(remaining_idx, 
                                    min(5-len(important_counties_idx), len(remaining_idx)), 
                                    replace=False)
    important_counties_idx.extend(additional_idx)

fig, axes = plt.subplots(len(important_counties_idx), 1, figsize=(20, 6*len(important_counties_idx)))
if len(important_counties_idx) == 1:
    axes = [axes]

for i, county_idx in enumerate(important_counties_idx):
    fips = locs[county_idx]
    county_name = fips_to_name[fips]
    
    axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 0], 
                label=f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', 
                alpha=0.9, linewidth=3, color='orange')
    axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 1], 
                label=f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', 
                alpha=0.9, linewidth=3, color='blue')
    axes[i].plot(ts, weather_pca_reshaped[:, county_idx, 2], 
                label=f'PC3 ({pca.explained_variance_ratio_[2]:.3f})', 
                alpha=0.9, linewidth=3, color='green')
    
    axes[i].set_xlabel('Time', fontsize=13)
    axes[i].set_ylabel('Principal Component Values', fontsize=13)
    
    title = f'Michigan Key County Weather Principal Components\nFIPS: {fips} | {county_name}'
    axes[i].set_title(title, fontsize=15, fontweight='bold')
    
    axes[i].legend(fontsize=12, loc='upper right')
    axes[i].grid(True, alpha=0.3)
    axes[i].tick_params(axis='x', rotation=45, labelsize=11)
    axes[i].tick_params(axis='y', labelsize=11)

plt.tight_layout()
plt.savefig(PCA_DIR+'michigan_important_counties_pca.png', dpi=300, bbox_inches='tight')
plt.show()

# Save analysis results
print("\nSaving analysis results...")

# Save county information
county_info = pd.DataFrame({
    'FIPS': locs,
    'County_Name': county_names,
    'County_Index': range(len(locs))
})
county_info.to_csv(PCA_DIR+'michigan_county_information.csv', index=False)

# Save principal component interpretations
pc_analysis_df = pd.DataFrame(pc_interpretations)
pc_analysis_df.to_csv(PCA_DIR+'michigan_pca_interpretation.csv', index=False)

# Save other result files
weather_pca_df = pd.DataFrame(
    weather_pca, 
    columns=[f'PC{i+1}' for i in range(n_components)]
)
weather_pca_df.to_csv(PCA_DIR+'michigan_weather_pca_results.csv', index=False)

components_df = pd.DataFrame(
    pca.components_.T, 
    index=feat_names,
    columns=[f'PC{i+1}' for i in range(n_components)]
)
components_df.to_csv(PCA_DIR+'michigan_weather_pca_components.csv')

variance_info = pd.DataFrame({
    'Component': [f'PC{i+1}' for i in range(n_components)],
    'Explained_Variance_Ratio': pca.explained_variance_ratio_,
    'Cumulative_Variance_Ratio': np.cumsum(pca.explained_variance_ratio_)
})
variance_info.to_csv(PCA_DIR+'michigan_weather_pca_variance.csv', index=False)

joblib.dump(pca, PCA_DIR+'michigan_weather_pca_model.pkl')
joblib.dump(scaler, PCA_DIR+'michigan_weather_scaler.pkl')

print("🎉 Michigan Weather PCA Analysis Complete!")
print("📁 Saved files:")
print("- michigan_weather_pca_analysis.png: 5-plot comprehensive analysis")
print(f"- michigan_pca_timeseries_page_XX.png: County time series ({n_pages} pages)")
print("- michigan_important_counties_pca.png: Key counties summary")
print("- michigan_county_information.csv: County FIPS and name mapping")
print("- michigan_pca_interpretation.csv: Principal component interpretations")
print("- michigan_weather_pca_results.csv: PCA-transformed data")
print("- michigan_weather_pca_components.csv: Principal component loading matrix")
print("- michigan_weather_pca_variance.csv: Variance explanation information")
print("- michigan_weather_pca_model.pkl: PCA model")
print("- michigan_weather_scaler.pkl: Standardization scaler")

print(f"\n🔧 Usage Instructions:")
print(f"weather_pca_reshaped shape: {weather_pca_reshaped.shape}")
print("This data maintains original spatiotemporal structure (time, location, principal_components)")
print("Can directly replace original weather data for subsequent modeling")

print(f"\n📊 Principal Component Summary:")
for analysis in pc_interpretations:
    print(f"  {analysis['interpretation']} (Explained variance: {analysis['variance_explained']:.3f})")
    print(f"    Positive loadings: {', '.join(analysis['top_positive'])}")
    print(f"    Negative loadings: {', '.join(analysis['top_negative'])}")
