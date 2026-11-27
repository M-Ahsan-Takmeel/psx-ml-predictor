"""Chronological training, evaluation, backtesting, and reporting for PSX direction models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, build_feature_dataset

SYMBOLS: tuple[str, ...] = ("LUCK", "OGDC")
TRAIN_RATIO: float = 0.80
PSX_TX_COST: float = 0.0020
OUTPUT_PATH = Path("output/prediction_report.png")


@dataclass
class ModelResult:
    """Stores out-of-sample evaluation metrics and equity curve for one model."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    cum_return: float
    flips: int
    equity_curve: pd.Series
    feature_importances: pd.Series | None = None


def build_models() -> dict[str, Pipeline]:
    """Instantiate leak-free sklearn pipelines with StandardScaler."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(random_state=42, max_iter=1000)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=5,
                        min_samples_leaf=10,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def simulate_strategy_equity(
    predictions: np.ndarray,
    next_returns: pd.Series,
    tx_cost: float = PSX_TX_COST,
) -> tuple[pd.Series, int]:
    """Simulate test-set equity curve deducting tx_cost on every position change."""
    positions = predictions.astype(float)
    prev_positions = np.concatenate(([0.0], positions[:-1]))
    flips_per_day = np.abs(positions - prev_positions)

    daily_returns = positions * next_returns.to_numpy(dtype=float) - tx_cost * flips_per_day
    equity_curve = pd.Series((1.0 + daily_returns).cumprod(), index=next_returns.index)
    total_flips = int(flips_per_day.sum())
    return equity_curve, total_flips


def evaluate_symbol(symbol: str) -> tuple[pd.Series, dict[str, ModelResult]]:
    """Run chronological split, training, evaluation, and backtest for one PSX symbol."""
    df = build_feature_dataset(symbol=symbol, lookback_years=5)
    split_idx = int(len(df) * TRAIN_RATIO)

    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    assert not train_df.empty and not test_df.empty, f"{symbol}: empty train/test split."
    assert train_df.index.max() < test_df.index.min(), f"{symbol}: chronological split violated."

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"]
    next_ret_test = test_df["next_ret"]

    bh_equity = pd.Series(
        (1.0 + next_ret_test.to_numpy(dtype=float)).cumprod(),
        index=test_df.index,
    )
    bh_cum_return = float(bh_equity.iloc[-1] - 1.0)

    print(f"\n{'=' * 72}")
    print(f"SYMBOL: {symbol}")
    print(f"Total clean samples : {len(df)}")
    print(
        f"Train split (80%)   : {len(train_df)} rows | "
        f"{train_df.index.min().date()} -> {train_df.index.max().date()} "
        f"(Up rate: {y_train.mean():.2%})"
    )
    print(
        f"Test split  (20%)   : {len(test_df)} rows | "
        f"{test_df.index.min().date()} -> {test_df.index.max().date()} "
        f"(Up rate: {y_test.mean():.2%})"
    )
    print(f"Buy & Hold Return   : {bh_cum_return:+.2%}")
    print("-" * 72)

    results: dict[str, ModelResult] = {}
    for model_name, pipeline in build_models().items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        equity_curve, total_flips = simulate_strategy_equity(
            predictions=y_pred,
            next_returns=next_ret_test,
            tx_cost=PSX_TX_COST,
        )
        cum_return = float(equity_curve.iloc[-1] - 1.0)

        estimator = pipeline.named_steps["model"]
        importances = None
        if hasattr(estimator, "feature_importances_"):
            importances = pd.Series(
                estimator.feature_importances_,
                index=FEATURE_COLUMNS,
            ).sort_values(ascending=False)

        result = ModelResult(
            name=model_name,
            accuracy=float(accuracy_score(y_test, y_pred)),
            precision=float(precision_score(y_test, y_pred, zero_division=0)),
            recall=float(recall_score(y_test, y_pred, zero_division=0)),
            f1=float(f1_score(y_test, y_pred, zero_division=0)),
            roc_auc=float(roc_auc_score(y_test, y_proba)),
            cum_return=cum_return,
            flips=total_flips,
            equity_curve=equity_curve,
            feature_importances=importances,
        )
        results[model_name] = result

        print(
            f"{model_name:<20} | "
            f"Acc: {result.accuracy:.4f} | "
            f"Prec: {result.precision:.4f} | "
            f"Rec: {result.recall:.4f} | "
            f"F1: {result.f1:.4f} | "
            f"AUC: {result.roc_auc:.4f} | "
            f"Strat Ret (net): {result.cum_return:+.2%} "
            f"(vs B&H: {result.cum_return - bh_cum_return:+.2%}, flips: {result.flips})"
        )

    return bh_equity, results


def plot_report(
    all_bh: dict[str, pd.Series],
    all_results: dict[str, dict[str, ModelResult]],
    output_path: Path = OUTPUT_PATH,
) -> None:
    """Render a 300 DPI 2x2 report of out-of-sample equity curves and top 8 RF importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 10))
    fig.suptitle(
        "PSX Next-Day Direction Prediction — Out-of-Sample Report (0.20% Tx Cost)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    colors = {
        "Logistic Regression": "#1f77b4",
        "Random Forest": "#2ca02c",
        "Buy & Hold": "#4d4d4d",
    }

    for row_idx, symbol in enumerate(SYMBOLS):
        bh_equity = all_bh[symbol]
        results = all_results[symbol]

        ax_eq = axes[row_idx, 0]
        ax_eq.plot(
            bh_equity.index,
            bh_equity.values,
            label=f"Buy & Hold ({bh_equity.iloc[-1] - 1.0:+.1%})",
            color=colors["Buy & Hold"],
            linestyle="--",
            linewidth=1.8,
        )
        for model_name, res in results.items():
            ax_eq.plot(
                res.equity_curve.index,
                res.equity_curve.values,
                label=f"{model_name} ({res.cum_return:+.1%})",
                color=colors[model_name],
                linewidth=2.0,
            )

        ax_eq.axhline(1.0, color="#999999", linestyle=":", linewidth=1.0)
        ax_eq.set_title(f"{symbol} — Out-of-Sample Equity Curve (Test Set)", fontsize=11, fontweight="bold")
        ax_eq.set_ylabel("Growth of 1.00 PKR")
        ax_eq.legend(loc="best", frameon=True, fontsize=9)
        ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_eq.tick_params(axis="x", rotation=25)

        ax_fi = axes[row_idx, 1]
        rf_importances = results["Random Forest"].feature_importances
        assert rf_importances is not None
        top8 = rf_importances.head(8).sort_values(ascending=True)

        bars = ax_fi.barh(top8.index, top8.values, color="#2ca02c", alpha=0.85)
        ax_fi.set_title(f"{symbol} — Top 8 Random Forest Feature Importances", fontsize=11, fontweight="bold")
        ax_fi.set_xlabel("Gini Importance")
        ax_fi.set_xlim(0, top8.max() * 1.18)

        for bar in bars:
            width = bar.get_width()
            ax_fi.text(
                width + top8.max() * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{width:.3f}",
                va="center",
                fontsize=8.5,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run full PSX ML pipeline across all configured equities and save report chart."""
    all_bh: dict[str, pd.Series] = {}
    all_results: dict[str, dict[str, ModelResult]] = {}

    for symbol in SYMBOLS:
        bh_equity, results = evaluate_symbol(symbol)
        all_bh[symbol] = bh_equity
        all_results[symbol] = results

    plot_report(all_bh=all_bh, all_results=all_results, output_path=OUTPUT_PATH)
    print(f"\nSaved 300 DPI report chart to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
