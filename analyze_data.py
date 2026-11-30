"""Generate the exploratory and baseline figures used in the project report."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from train_model import FEATURES, load_india_data

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "india_fare_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "analysis_outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

COLORS = {"Delhi NCR": "#1976D2", "Bengaluru": "#E87500"}


def save_fare_distributions(trips: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.55), constrained_layout=True)
    for city, group in trips.groupby("city"):
        ax.hist(
            group["fare_inr"], bins=45, alpha=0.55, density=True,
            label=city, color=COLORS.get(city),
        )
    ax.set(xlabel="Recorded fare (INR)", ylabel="Density")
    ax.legend(title="City", fontsize=8, title_fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES_DIR / "figure_02_fare_distribution.png", dpi=180)
    plt.close(fig)


def save_distance_scatter(trips: pd.DataFrame) -> None:
    sample = trips.sample(n=min(4_000, len(trips)), random_state=42)
    fig, ax = plt.subplots(figsize=(6.6, 3.9), constrained_layout=True)
    for city, group in sample.groupby("city"):
        ax.scatter(
            group["distance_km"], group["fare_inr"], s=12, alpha=0.35,
            label=city, color=COLORS.get(city), edgecolors="none",
        )
    ax.set(xlabel="Ride distance (km)", ylabel="Recorded fare (INR)")
    ax.legend(title="City", loc="upper left", fontsize=8, title_fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(FIGURES_DIR / "figure_03_distance_vs_fare.png", dpi=180)
    plt.close(fig)


def save_hourly_fares(trips: pd.DataFrame) -> None:
    hourly = trips.groupby(["city", "pickup_hour"])["fare_inr"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    for city, group in hourly.groupby("city"):
        ax.plot(
            group["pickup_hour"], group["fare_inr"], marker="o", markersize=3,
            label=city, color=COLORS.get(city),
        )
    ax.set(xlabel="Pickup hour (0–23)", ylabel="Mean fare (INR)", xticks=range(0, 24, 2))
    ax.legend(title="City", fontsize=8, title_fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(FIGURES_DIR / "figure_04_mean_fare_by_hour.png", dpi=180)
    plt.close(fig)


def evaluate_baselines(trips: pd.DataFrame, artifact: dict) -> dict:
    if len(trips) < 100:
        raise ValueError(f"Only {len(trips)} usable trips were found.")

    train_idx, test_idx = train_test_split(
        np.arange(len(trips)), test_size=0.20, random_state=42,
        stratify=trips["city"],
    )
    train = trips.loc[train_idx]
    test = trips.loc[test_idx]
    model = artifact["model"]
    prediction = model.predict(test[FEATURES])
    y_test = test["fare_inr"].to_numpy()

    train_mean = float(train["fare_inr"].mean())
    train_median = float(train["fare_inr"].median())
    results = {
        "overall": {
            "test_rows": int(len(test)),
            "model_mae_inr": float(mean_absolute_error(y_test, prediction)),
            "training_mean_baseline_mae_inr": float(mean_absolute_error(y_test, np.full(len(test), train_mean))),
            "training_median_baseline_mae_inr": float(mean_absolute_error(y_test, np.full(len(test), train_median))),
        },
        "by_city": {},
    }

    for city, test_group in test.assign(prediction=prediction).groupby("city"):
        city_train = train.loc[train["city"].eq(city), "fare_inr"]
        city_y = test_group["fare_inr"].to_numpy()
        results["by_city"][city] = {
            "test_rows": int(len(test_group)),
            "model_mae_inr": float(mean_absolute_error(city_y, test_group["prediction"])),
            "training_mean_baseline_mae_inr": float(mean_absolute_error(city_y, np.full(len(city_y), city_train.mean()))),
            "training_median_baseline_mae_inr": float(mean_absolute_error(city_y, np.full(len(city_y), city_train.median()))),
        }

    labels = ["Model", "Train mean", "Train median"]
    vals = [
        results["overall"]["model_mae_inr"],
        results["overall"]["training_mean_baseline_mae_inr"],
        results["overall"]["training_median_baseline_mae_inr"],
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    bars = ax.bar(labels, vals, color=["#087E8B", "#1976D2", "#E3B341"], width=0.62)
    ax.bar_label(bars, labels=[f"₹{v:,.2f}" for v in vals], padding=4, fontsize=9)
    ax.set(ylabel="Mean absolute error (INR)")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES_DIR / "figure_07_model_vs_baselines.png", dpi=180)
    plt.close(fig)
    return results


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python train_model.py` first.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    trips = load_india_data()
    artifact = joblib.load(MODEL_PATH)

    save_fare_distributions(trips)
    save_distance_scatter(trips)
    save_hourly_fares(trips)
    metrics = evaluate_baselines(trips, artifact)

    correlations = {
        "distance_vs_fare": float(trips["distance_km"].corr(trips["fare_inr"])),
        "pickup_hour_vs_fare": float(trips["pickup_hour"].corr(trips["fare_inr"])),
    }
    summary = {
        "usable_rows": int(len(trips)),
        "rows_by_city": {str(k): int(v) for k, v in trips["city"].value_counts().items()},
        "correlations": correlations,
        "baseline_metrics": metrics,
        "figures": [
            "figure_02_fare_distribution.png",
            "figure_03_distance_vs_fare.png",
            "figure_04_mean_fare_by_hour.png",
            "figure_07_model_vs_baselines.png",
        ],
    }
    (OUTPUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Usable trips: {len(trips):,}")
    print(f"Distance/fare correlation: {correlations['distance_vs_fare']:.4f}")
    print(f"Hour/fare correlation: {correlations['pickup_hour_vs_fare']:.4f}")
    print(json.dumps(metrics, indent=2))
    print(f"Figures and summary saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
