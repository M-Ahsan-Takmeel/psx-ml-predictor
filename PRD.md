# Project 2: PSX Next-Day Direction Prediction Model

## Objective
Build a leak-free, portfolio-grade machine learning pipeline that predicts next-day price direction (Up = 1, Down = 0) for Pakistan Stock Exchange (PSX) equities.

## Environment & Stack
- Python 3.13 (`.venv`)
- Libraries: `psxdata`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`
- Assets: `LUCK` (Lucky Cement) and `OGDC` (Oil & Gas Development Company)
- Lookback: Last 5 years of daily OHLCV data via `psxdata`

## Technical Requirements

### 1. Feature Engineering (`features.py`)
- Sort data chronologically ascending by `date` (`DatetimeIndex`).
- Strictly lagged / past-only features (zero lookahead bias):
  - 1-day, 5-day, and 10-day returns
  - Price-to-SMA ratios (10-day, 20-day, 50-day)
  - 14-day RSI
  - 10-day rolling volatility
  - 5-day volume change ratio
- Target: `1` if next day's `close > today's close`, else `0`.
- Drop NaN rows cleanly after feature and target creation.

### 2. Modeling & Validation (`train_predict.py`)
- Strict chronological 80% train / 20% test split (never shuffle).
- Compare `LogisticRegression` baseline vs. `RandomForestClassifier` using `scikit-learn` `Pipeline` + `StandardScaler`.
- Print out-of-sample test metrics for each asset and model:
  - Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - Simulated ML strategy cumulative return vs. Buy-and-Hold on the test set, deducting a 0.20% PSX transaction cost on every signal flip.

### 3. Visual Output (`output/prediction_report.png`)
- 300 DPI 2-panel chart:
  - Panel 1: Out-of-sample ML Strategy Equity Curve vs. Buy-and-Hold
  - Panel 2: Top 8 Random Forest Feature Importances

## Deliverables
- `features.py`
- `train_predict.py`
- `output/prediction_report.png`
- `README.md`, `requirements.txt`, `.gitignore`
