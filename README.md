# Power Outage Prediction for 2025 INFORMS Data Mining Challenge

This repository contains the solution from **Team 12 (Haoran Ye, Qiuzhuang Sun, Yang Yang)** for the **2025 INFORMS Data Mining Society Data Challenge**. Our approach focuses on predicting short-term, county-level power outages in Michigan during extreme weather events.

Our final model achieved an **RMSE of 177.2**, which is a **significant 8.4% improvement** over the baseline model (RMSE 193.4).

## Key Insight: "Less is More"

While we experimented with complex deep learning architectures like Transformers, LSTMs, and GNNs, we found they severely overfit on this dataset. Our key takeaway is that for limited and noisy time-series data, a **well-crafted classical statistical model outperforms complex "black-box" approaches**.

Our winning solution is based on a robust pipeline of independent, county-level **SARIMAX** models, enhanced with careful feature engineering and a resilient training strategy.

## Methodology

We treat the 83 counties in Michigan as independent time-series problems, allowing us to train specialized models for each location in parallel. The core of our solution is the `SARIMAX(1,0,1)` model.

The main training and prediction logic is implemented in `Train_SARIMAX.py`.

### 1. Simplified & Effective Feature Engineering

For each county, we build a rich set of exogenous features to feed into the SARIMAX model. The function `build_simplified_exogenous_features` creates features including:

* **Tracked Indicator**: The `tracked` variable provided in the dataset.
* **Time Embeddings**: Cyclical `sin/cos` features to encode the hour of the day.
* **Lagged Outages**: Historical outage counts from 1 and 24 hours prior to capture auto-correlation.
* **Lagged Weather**: Key weather metrics from 1 and 6 hours prior to model delayed impacts.
* **Top Weather Variables**: A curated selection of the 10 most impactful weather features.

### 2. Automated Feature Preprocessing

To ensure robustness and prevent model fitting errors, we developed a `FeatureProcessor` class that performs the following steps before training:

1.  **Remove Constant Features**: Excludes any feature that has zero variance.
2.  **Remove Highly Correlated Features**: To reduce multicollinearity, it removes features with a Pearson correlation greater than 0.95.
3.  **Standardization**: Scales all remaining features using `StandardScaler`.

This processor is fitted on the training data and then used to transform the features for the forecast period, ensuring consistency.

### 3. Robust Training & Fallback Strategy

Training time-series models at scale can be brittle. Our `safe_fit_sarimax_with_exog` function implements a hierarchical fallback mechanism to guarantee a prediction for every county:

1.  **Primary Model (SARIMAX)**: We first attempt to fit a `SARIMAX(1,0,1)` model, iterating through multiple optimizers (`lbfgs`, `bfgs`, `nm`) to ensure convergence.
2.  **Secondary Model (ARIMA)**: If SARIMAX fails for any reason, the system automatically falls back to a simpler `ARIMA(1,0,1)` model (without exogenous weather features).
3.  **Final Fallback (Historical Mean)**: If both models fail to fit, we use the 7-day historical average outage count for that county as a stable, common-sense prediction.

Finally, all predictions are clamped at zero to ensure non-negative outputs.

## Project Structure

The repository is organized as follows, separating utility functions, core source code, and demonstration scripts.

```
.
├── code/
│   ├── demo/              # Demonstration scripts for different models
│   │   ├── demo_evaluate.py
│   │   └── demo_sarima.py
│   ├── src/               # Core source code for data processing and training
│   │   ├── preprocess_dataset/
│   │   └── train/
│   └── utils/             # Helper functions and configuration files
│       ├── config.py
│       ├── data_loading.py
│       └── dataset.py
├── data/                  # (Not in repo) Raw and processed datasets
├── results/               # (Not in repo) Prediction outputs
└── Train_SARIMAX.py       # Main script to run the training and prediction pipeline
```

## How to Run

### 1. Prerequisites

Make sure you have Python 3.8+ installed. You can install the required libraries using pip:

```bash
pip install pandas numpy xarray statsmodels scikit-learn
```

### 2. Data Setup

Create a `data/` directory in the project root and place the competition datasets inside:

* `data/train_cleaned.nc`
* `data/test_24h.nc`
* `data/test_48h.nc`

### 3. Execute the Pipeline

Run the main script from the project's root directory. The script will automatically process the data, train a model for each of the 83 counties, generate predictions, and save the output files.

```bash
python Train_SARIMAX.py
```

The final prediction files will be saved in the `results/sarimax_enhanced_1/` directory.

## Team Members

* **Haoran Ye** (National University of Singapore)
* **Qiuzhuang Sun** (Singapore Management University)
* **Yang Yang** (University of Macau)