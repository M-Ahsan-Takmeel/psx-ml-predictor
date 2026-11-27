# PSX Next-Day Direction Prediction Model

A leak-free, chronological machine learning pipeline that predicts next-day price direction (`Up = 1`, `Down = 0`) for Pakistan Stock Exchange (PSX) equities using daily OHLCV data via [`psxdata`](https://pypi.org/project/psxdata/).

Evaluated across two benchmark PSX blue chips — **Lucky Cement (`LUCK`)** and **Oil & Gas Development Company (`OGDC`)** — over a trailing 5-year lookback window with realistic PSX transaction costs (`0.20%` per position flip).

---

## Anti-Leakage & Data Engineering Pipeline

Financial time-series ML fails silently when future information leaks into feature normalization, splits, or data cleaning. [`features.py`](features.py) and [`train_predict.py`](train_predict.py) enforce strict temporal hygiene:

1. **Chronological Ordering & Boundary Cleaning:**
   - `psxdata.stocks()` returns rows in descending date order with a `RangeIndex` and a corrupted trailing `2016-11-27` row.
   - `load_psx_ohlcv()` parses `date` as a `DatetimeIndex`, sorts strictly ascending (`sort_index()`), deduplicates (`keep="last"`), and filters to the trailing 5 years from the latest available bar.
   - `volume` is cast from nullable `Int64` to `float64` with `0` replaced by `NaN` prior to ratio calculations so zero-volume days never produce `inf`.
2. **Strictly Backward-Looking Features (Computed at Close of Day $t$):**
   - **Momentum / Returns:** 1-day (`ret_1d`), 5-day (`ret_5d`), and 10-day (`ret_10d`) percentage returns
   - **Trend / Mean Reversion:** Price-to-SMA ratios over 10, 20, and 50 trading days (`price_to_sma_10`, `price_to_sma_20`, `price_to_sma_50`)
   - **Oscillator:** 14-day Wilder RSI (`rsi_14`) via `ewm(alpha=1/14, min_periods=14, adjust=False)`
   - **Volatility & Liquidity:** 10-day rolling return standard deviation (`volatility_10d`) and 5-day volume change ratio (`vol_chg_5d`)
3. **Target & Backtest Separation:**
   - Binary target: `1` if `close[t+1] > close[t]`, else `0`.
   - `next_ret = close.shift(-1) / close - 1` is retained solely for out-of-sample backtesting and is never included in `X`.
   - Runtime assertions verify monotonic ascending timestamps, zero duplicate dates, and zero remaining `NaN` or `inf` values after `dropna()`.
4. **Strict Chronological Split & `Pipeline` Isolation:**
   - Strict `80%` train / `20%` test split (`shuffle=False`) with an explicit assertion that `train_df.index.max() < test_df.index.min()`.
   - `StandardScaler` is encapsulated inside a `scikit-learn` `Pipeline` (`LogisticRegression` and `RandomForestClassifier`) so scaling parameters are fit strictly on `X_train`.

---

## Out-of-Sample Results

Backtested on the strictly out-of-sample 20% test window. Strategy positions (`1` = long next day, `0` = cash) are determined at the close of day $t$ and earn `next_ret[t]`, deducting a **0.20% (`0.0020`) PSX transaction cost** on every position change (`abs(pred[t] - prev_pos)`), including initial entry if `pred[0] == 1`.

### LUCK — Lucky Cement
- **Total Clean Samples:** `1,185` (`2022-02-04` → `2026-11-26`)
- **Train Split (80%):** `948` rows (`2022-02-04` → `2025-12-11`, Up rate: `49.89%`)
- **Test Split (20%):** `237` rows (`2025-12-12` → `2026-11-26`, Up rate: `45.57%`)
- **Buy & Hold Return:** **`-13.34%`**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Net Return | vs. Buy & Hold | Signal Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | 47.68% | 42.31% | 40.74% | 0.4151 | 0.4671 | -11.98% | **+1.36%** | 83 |
| **RandomForestClassifier** | **53.59%** | **48.89%** | 40.74% | **0.4444** | **0.5478** | **-11.53%** | **+1.81%** | 80 |

### OGDC — Oil & Gas Development Company
- **Total Clean Samples:** `1,190` (`2022-02-04` → `2026-11-26`)
- **Train Split (80%):** `952` rows (`2022-02-04` → `2025-12-10`, Up rate: `47.48%`)
- **Test Split (20%):** `238` rows (`2025-12-11` → `2026-11-26`, Up rate: `50.00%`)
- **Buy & Hold Return:** **`+13.63%`**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Net Return | vs. Buy & Hold | Signal Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | **46.64%** | 42.59% | 19.33% | 0.2659 | **0.4968** | -15.70% | -29.33% | 30 |
| **RandomForestClassifier** | 45.80% | **43.24%** | **26.89%** | **0.3316** | 0.4470 | **+0.78%** | -12.85% | 68 |

---

## Visual Report

![PSX Out-of-Sample Prediction Report](output/prediction_report.png)

---

## Key Quantitative Findings & Future Improvements

- **Regime Sensitivity:** In `LUCK`'s bearish test regime (`-13.34%` Buy & Hold), staying in cash during down-predicted days enabled both models to beat Buy & Hold on a net basis (`+1.81%` relative outperformance for Random Forest, `53.59%` accuracy, `0.5478` AUC). Conversely, in `OGDC`'s bullish regime (`+13.63%` Buy & Hold), low recall (`19.33%`–`26.89%`) caused under-participation in the rally.
- **PSX Transaction Cost Drag:** Frequent daily flipping (`68`–`83` flips across ~237–238 trading days) incurs roughly `13.6%`–`16.6%` in cumulative friction at `0.20%` per trade, eroding thin daily classification edges.
- **Next Steps:**
  1. **Probability Threshold & Hysteresis Bands:** Require $P(\text{Up}) > 0.55$ to enter and $P(\text{Up}) < 0.45$ to exit to suppress noise-driven signal churn.
  2. **Walk-Forward Cross-Validation:** Replace the single 80/20 split with expanding-window walk-forward validation across multiple market regimes.
  3. **Cross-Asset & Macro Features:** Incorporate KSE-100 index momentum, sector relative strength, and macro signals (e.g., SBP policy rate / USD-PKR changes).

---

## Project Structure

```text
psx-ml-predictor/
├── features.py                 # Leak-free data loader, technical indicators, and target builder
├── train_predict.py            # Chronological split, sklearn Pipelines, backtest, and 300 DPI plotting
├── output/
│   └── prediction_report.png   # 2x2 out-of-sample equity curves & top-8 RF feature importances
├── requirements.txt            # Pinned runtime dependencies
├── .gitignore
├── PRD.md
└── README.md
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_predict.py
```

Running `train_predict.py` prints all chronological split dates, out-of-sample classification metrics, net-of-cost strategy returns, and regenerates `output/prediction_report.png` at 300 DPI.
