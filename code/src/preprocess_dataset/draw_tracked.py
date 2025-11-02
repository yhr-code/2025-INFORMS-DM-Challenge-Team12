import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import json
import pandas as pd
from matplotlib.patches import Patch
import matplotlib.patches as mpatches
from utils.config import *

# Set English font and style
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

FIGURE = "figure/"
JSON_DIR = "json/"

# Create figure directory
if not os.path.exists(FIGURE):
    os.makedirs(FIGURE)

# Load all JSONL files
def load_jsonl_data(file_path):
    """Load data from JSONL file"""
    data = []
    if not os.path.exists(file_path):
        print(f"Warning: File {file_path} not found!")
        return None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    
    print(f"Loaded {len(data)} records from {file_path}")
    return data

# Load all datasets
print("Loading all JSONL datasets...")
tracked_stats = load_jsonl_data(os.path.join(JSON_DIR, "county_tracked_statistics_cleaned.jsonl"))
out_stats = load_jsonl_data(os.path.join(JSON_DIR, "county_out_statistics_cleaned.jsonl"))
relationships = load_jsonl_data(os.path.join(JSON_DIR, "county_tracked_out_relationships.jsonl"))

# Check if all data loaded successfully
if not all([tracked_stats, out_stats, relationships]):
    print("Error: Some data files are missing!")
    exit()

# Extract data for visualization
county_ids = np.array([stat['county_id'] for stat in tracked_stats])
tracked_means = np.array([stat['basic_stats']['mean'] for stat in tracked_stats])
tracked_cvs = np.array([stat['volatility_metrics']['coefficient_of_variation'] for stat in tracked_stats])

out_means = np.array([stat['basic_stats']['mean'] for stat in out_stats])
out_cvs = np.array([stat['volatility_metrics']['coefficient_of_variation'] for stat in out_stats])

correlations = np.array([rel['correlation'] for rel in relationships])

print(f"Data loaded successfully for {len(county_ids)} counties")

# ==================== Chart 1: Tracked人口分布直方图 ====================
plt.figure(figsize=(16, 10))

# 创建直方图
n_bins = 20
counts, bins, patches = plt.hist(tracked_means, bins=n_bins, color='#2E86AB', alpha=0.7, 
                                edgecolor='black', linewidth=1.2)

# 高亮最高和最低的bin
max_idx = np.argmax(tracked_means)
min_idx = np.argmin(tracked_means)

# 找到最高和最低值所在的bin
max_bin_idx = np.digitize(tracked_means[max_idx], bins) - 1
min_bin_idx = np.digitize(tracked_means[min_idx], bins) - 1

# 高亮对应的bin
if max_bin_idx < len(patches):
    patches[max_bin_idx].set_facecolor('#FF6B6B')  # 红色
if min_bin_idx < len(patches) and min_bin_idx != max_bin_idx:
    patches[min_bin_idx].set_facecolor('#00FF7F')  # 绿色

plt.title('Michigan 83 Counties: Tracked Population Distribution\n(Histogram of Average Population)', 
          fontsize=28, fontweight='bold', pad=40)
plt.xlabel('Average Tracked Population', fontsize=22, fontweight='bold')
plt.ylabel('Number of Counties', fontsize=22, fontweight='bold')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

# 格式化x轴
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K'))

# 添加统计信息
mean_tracked = np.mean(tracked_means)
median_tracked = np.median(tracked_means)
std_tracked = np.std(tracked_means)

plt.axvline(x=mean_tracked, color='red', linestyle='--', linewidth=3, alpha=0.8, label=f'Mean: {mean_tracked:,.0f}')
plt.axvline(x=median_tracked, color='orange', linestyle='--', linewidth=3, alpha=0.8, label=f'Median: {median_tracked:,.0f}')

# 标注最高和最低的县
plt.annotate(f'Highest: County {county_ids[max_idx]}\n{tracked_means[max_idx]:,.0f}', 
             xy=(tracked_means[max_idx], 0.5), 
             xytext=(tracked_means[max_idx] - 200000, 8),
             arrowprops=dict(arrowstyle='->', color='red', lw=2),
             fontsize=14, color='red', fontweight='bold', ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.8))

plt.annotate(f'Lowest: County {county_ids[min_idx]}\n{tracked_means[min_idx]:,.0f}', 
             xy=(tracked_means[min_idx], 0.5), 
             xytext=(tracked_means[min_idx] + 150000, 6),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=14, color='green', fontweight='bold', ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))

# 统计文本框放在左下角
stats_text = f'Population Statistics:\n• Mean: {mean_tracked:,.0f}\n• Median: {median_tracked:,.0f}\n• Std Dev: {std_tracked:,.0f}\n• Range: {tracked_means.min():,.0f} - {tracked_means.max():,.0f}\n• Counties > 10K: {np.sum(tracked_means > 10000)}\n• Total Counties: {len(county_ids)}'
plt.text(0.13, 0.98, stats_text, transform=plt.gca().transAxes,
         fontsize=14, verticalalignment='top',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue', alpha=0.8))

plt.legend(fontsize=16, loc='upper right')
plt.grid(True, alpha=0.3, axis='y')

plt.savefig(os.path.join(FIGURE, '1_tracked_population_histogram.png'), 
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

# ==================== Chart 2: Out停电报告数分布直方图 ====================
plt.figure(figsize=(16, 10))

# 创建直方图
n_bins = 20
counts, bins, patches = plt.hist(out_means, bins=n_bins, color='#FF6B6B', alpha=0.7, 
                                edgecolor='black', linewidth=1.2)

# 高亮最高和最低的bin
max_idx_out = np.argmax(out_means)
min_idx_out = np.argmin(out_means)

# 找到最高和最低值所在的bin
max_bin_idx = np.digitize(out_means[max_idx_out], bins) - 1
min_bin_idx = np.digitize(out_means[min_idx_out], bins) - 1

# 高亮对应的bin
if max_bin_idx < len(patches):
    patches[max_bin_idx].set_facecolor('#8B0000')  # 深红色
if min_bin_idx < len(patches) and min_bin_idx != max_bin_idx:
    patches[min_bin_idx].set_facecolor('#FFB6C1')  # 浅红色

plt.title('Michigan 83 Counties: Out (Power Outage) Reports Distribution\n(Histogram of Average Outage Reports)', 
          fontsize=28, fontweight='bold', pad=40)
plt.xlabel('Average Out Reports', fontsize=22, fontweight='bold')
plt.ylabel('Number of Counties', fontsize=22, fontweight='bold')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

# 添加统计信息
mean_out = np.mean(out_means)
median_out = np.median(out_means)
std_out = np.std(out_means)

plt.axvline(x=mean_out, color='blue', linestyle='--', linewidth=3, alpha=0.8, label=f'Mean: {mean_out:,.0f}')
plt.axvline(x=median_out, color='purple', linestyle='--', linewidth=3, alpha=0.8, label=f'Median: {median_out:,.0f}')

# 标注最高和最低的县
plt.annotate(f'Highest: County {county_ids[max_idx_out]}\n{out_means[max_idx_out]:,.0f}', 
             xy=(out_means[max_idx_out], 0.5), 
             xytext=(out_means[max_idx_out] - 200, 15),
             arrowprops=dict(arrowstyle='->', color='darkred', lw=2),
             fontsize=14, color='darkred', fontweight='bold', ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='mistyrose', alpha=0.8))

plt.annotate(f'Lowest: County {county_ids[min_idx_out]}\n{out_means[min_idx_out]:,.0f}', 
             xy=(out_means[min_idx_out], 0.5), 
             xytext=(out_means[min_idx_out] + 150, 12),
             arrowprops=dict(arrowstyle='->', color='darkred', lw=2),
             fontsize=14, color='darkred', fontweight='bold', ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='mistyrose', alpha=0.8))

# 统计文本框放在左边
stats_text = f'Outage Statistics:\n• Mean: {mean_out:,.0f}\n• Median: {median_out:,.0f}\n• Std Dev: {std_out:,.0f}\n• Range: {out_means.min():,.0f} - {out_means.max():,.0f}\n• Counties > 100: {np.sum(out_means > 100)}\n• Total Counties: {len(county_ids)}'
plt.text(0.15, 0.98, stats_text, transform=plt.gca().transAxes,
         fontsize=14, verticalalignment='top',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='lightcoral', alpha=0.8))

plt.legend(fontsize=16, loc='upper right')
plt.grid(True, alpha=0.3, axis='y')

plt.savefig(os.path.join(FIGURE, '2_out_reports_histogram.png'), 
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()


# ==================== Chart 3: Tracked vs Out 拟合关系图 (修改版) ====================
plt.figure(figsize=(16, 12))

# 创建散点图
plt.scatter(tracked_means, out_means, s=120, alpha=0.7, c='#4ECDC4', edgecolors='black', linewidth=1)

# 添加拟合线
z = np.polyfit(tracked_means, out_means, 1)
p = np.poly1d(z)
x_trend = np.linspace(tracked_means.min(), tracked_means.max(), 100)
y_trend = p(x_trend)
plt.plot(x_trend, y_trend, "r-", alpha=0.8, linewidth=4, 
         label=f'Linear Fit: y = {z[0]:.3f}x + {z[1]:.0f}')

# 添加对角线（完美相关）
max_val = max(np.max(tracked_means), np.max(out_means))
min_val = min(np.min(tracked_means), np.min(out_means))
plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=2, 
         label='Perfect Correlation (y=x)')

plt.title('Tracked Population vs Out Reports: Relationship Analysis\n(Linear Regression Fitting)', 
          fontsize=28, fontweight='bold', pad=40)
plt.xlabel('Tracked Mean Population', fontsize=22, fontweight='bold')
plt.ylabel('Out Mean Reports', fontsize=22, fontweight='bold')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

# 修改：设置y轴范围为0-800
plt.ylim(0, 800)

# 格式化x轴
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K'))

# 计算拟合统计
correlation = np.corrcoef(tracked_means, out_means)[0,1]
r_squared = correlation**2

# 计算残差
y_pred = p(tracked_means)
residuals = out_means - y_pred
rmse = np.sqrt(np.mean(residuals**2))

# 添加拟合统计信息
fit_text = f'Fitting Statistics:\n• Correlation (r): {correlation:.3f}\n• R-squared: {r_squared:.3f}\n• RMSE: {rmse:.0f}\n• Slope: {z[0]:.3f}\n• Intercept: {z[1]:.0f}'
plt.text(0.02, 0.98, fit_text, transform=plt.gca().transAxes,
         fontsize=16, verticalalignment='top',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.9))

# 标注一些特殊点
# 最大偏差点
max_residual_idx = np.argmax(np.abs(residuals))
plt.annotate(f'Max Deviation\nCounty {county_ids[max_residual_idx]}', 
             xy=(tracked_means[max_residual_idx], out_means[max_residual_idx]), 
             xytext=(tracked_means[max_residual_idx] + 50000, out_means[max_residual_idx] + 50),
             arrowprops=dict(arrowstyle='->', color='red', lw=2),
             fontsize=12, color='red', fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.8))

plt.legend(fontsize=16, loc='lower right')
plt.grid(True, alpha=0.3)

plt.savefig(os.path.join(FIGURE, '3_tracked_vs_out_fitting_v2.png'), 
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

# ==================== Chart 4: Tracked CV分布图 (修改版) ====================
plt.figure(figsize=(16, 10))

# 创建柱状图
bars = plt.bar(range(len(county_ids)), tracked_cvs, color='#9B59B6', alpha=0.8, edgecolor='black', linewidth=0.5)

# 找到县57的索引
county_57_idx = None
for i, county_id in enumerate(county_ids):
    if county_id == 57:
        county_57_idx = i
        break

# 标出县57（如果存在）
if county_57_idx is not None:
    bars[county_57_idx].set_color('#FF0000')  # 红色标出县57
    bars[county_57_idx].set_alpha(1.0)
    bars[county_57_idx].set_linewidth(3)

# 找到其他离群值（CV > 0.05，降低阈值以显示更多离群值）
mean_cv = np.mean(tracked_cvs)
std_cv = np.std(tracked_cvs)
outlier_threshold = 0.05  # 简化阈值
outlier_indices = np.where(tracked_cvs > outlier_threshold)[0]

# 标出其他离群值
for idx in outlier_indices:
    if idx != county_57_idx:  # 避免重复标记县57
        bars[idx].set_color('#FFA500')  # 橙色标出其他离群值
        bars[idx].set_alpha(0.9)
        bars[idx].set_linewidth(2)

plt.title('Michigan 83 Counties: Tracked Population Volatility (CV)\n(County 57 and Other Outliers Highlighted)', 
          fontsize=28, fontweight='bold', pad=40)
plt.xlabel('County Index', fontsize=22, fontweight='bold')
plt.ylabel('Coefficient of Variation (CV)', fontsize=22, fontweight='bold')
plt.xticks(fontsize=16)
plt.yticks(fontsize=18)

# 添加统计线 - 只保留均值线
plt.axhline(y=mean_cv, color='blue', linestyle='--', linewidth=3, alpha=0.8, label=f'Mean CV: {mean_cv:.4f}')

# 修改：标注县57放在柱子左边
if county_57_idx is not None:
    plt.annotate(f'County 57 (Outlier)\nCV = {tracked_cvs[county_57_idx]:.4f}', 
                 xy=(county_57_idx, tracked_cvs[county_57_idx]), 
                 xytext=(county_57_idx-15, tracked_cvs[county_57_idx]),  # 放在左边
                 arrowprops=dict(arrowstyle='->', color='red', lw=3),
                 fontsize=16, color='red', fontweight='bold', ha='center',
                 bbox=dict(boxstyle="round,pad=0.5", facecolor='yellow', alpha=0.9, edgecolor='red', linewidth=2))

# 修改：标注其他离群值也放在左边
outlier_count = 0
for idx in outlier_indices:
    if idx != county_57_idx and outlier_count < 2:  # 只标注前2个
        plt.annotate(f'County {county_ids[idx]}\nCV = {tracked_cvs[idx]:.4f}', 
                     xy=(idx, tracked_cvs[idx]), 
                     xytext=(idx-10, tracked_cvs[idx]),  # 放在左边
                     arrowprops=dict(arrowstyle='->', color='orange', lw=2),
                     fontsize=12, color='orange', fontweight='bold', ha='center',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))
        outlier_count += 1

# 添加统计文本框
median_cv = np.median(tracked_cvs)
outlier_count_total = len(outlier_indices)
county_57_cv = tracked_cvs[county_57_idx] if county_57_idx is not None else "N/A"

stats_text = f'CV Statistics:\n• Mean: {mean_cv:.4f}\n• Median: {median_cv:.4f}\n• Std Dev: {std_cv:.4f}\n• Outliers (>{outlier_threshold:.3f}): {outlier_count_total}\n• County 57 CV: {county_57_cv}'
plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
         fontsize=14, verticalalignment='top',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='lightsteelblue', alpha=0.8))

# 创建自定义图例
legend_elements = [
    Patch(facecolor='#9B59B6', label='Normal Counties'),
    Patch(facecolor='#FF0000', label='County 57 (Special Outlier)'),
    Patch(facecolor='#FFA500', label='Other Outliers'),
    plt.Line2D([0], [0], color='blue', linestyle='--', linewidth=3, label='Mean CV')
]

plt.legend(handles=legend_elements, fontsize=16, loc='upper right')
plt.grid(True, alpha=0.3, axis='y')

plt.savefig(os.path.join(FIGURE, '4_tracked_cv_outliers_v2.png'), 
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

# ==================== 总结统计 ====================
print("\n" + "="*80)
print("MICHIGAN POWER GRID ANALYSIS SUMMARY (UPDATED)")
print("="*80)

print(f"📊 BASIC STATISTICS:")
print(f"   • Total Counties: {len(county_ids)}")
print(f"   • Tracked Population - Mean: {mean_tracked:,.0f}, Range: {tracked_means.min():,.0f} - {tracked_means.max():,.0f}")
print(f"   • Out Reports - Mean: {mean_out:,.0f}, Range: {out_means.min():,.0f} - {out_means.max():,.0f}")

print(f"\n🔗 RELATIONSHIP ANALYSIS:")
print(f"   • Correlation: {correlation:.3f}")
print(f"   • R-squared: {r_squared:.3f}")
print(f"   • Linear Equation: Out = {z[0]:.3f} × Tracked + {z[1]:.0f}")

print(f"\n📊 VOLATILITY ANALYSIS:")
print(f"   • Mean CV: {mean_cv:.4f}")
print(f"   • Outlier Threshold: {outlier_threshold:.3f}")
print(f"   • Number of Outliers: {outlier_count_total}")
if county_57_idx is not None:
    print(f"   • County 57 CV: {tracked_cvs[county_57_idx]:.4f} (Rank: {np.sum(tracked_cvs > tracked_cvs[county_57_idx]) + 1})")
else:
    print(f"   • County 57: Not found in dataset")

print(f"\n💾 UPDATED CHARTS:")
print(f"   • 1. Tracked Population Distribution (stats moved to bottom-left)")
print(f"   • 2. Out Reports Distribution (annotations moved inside)")  
print(f"   • 3. Tracked vs Out Fitting (y-axis limited to 0-800)")
print(f"   • 4. Tracked CV (outlier threshold removed, annotations moved left)")

print(f"\n📁 All updated figures saved to: {FIGURE}")
print("="*80)
