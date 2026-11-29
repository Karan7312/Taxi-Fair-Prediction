"""Train an India-focused fare estimator from the bundled city datasets."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "india_fare_model.joblib"

CATEGORICAL_FEATURES = [
    "city",
    "service",
    "pickup_location",
    "dropoff_location",
]
NUMERIC_FEATURES = [
    "pickup_hour",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("Unknown").astype(str).str.strip().replace("", "Unknown")


def load_india_data() -> pd.DataFrame:
    """Load completed trips from Delhi NCR and Bengaluru, with a common schema."""
    ncr_path = PROJECT_DIR / "ncr_ride_bookings.csv"
    bengaluru_path = PROJECT_DIR / "rides_data.csv"
    missing = [p.name for p in (ncr_path, bengaluru_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing India dataset file(s): " + ", ".join(missing)
        )

    ncr = pd.read_csv(
        ncr_path,
        usecols=[
            "Date", "Time", "Booking Status", "Vehicle Type",
            "Pickup Location", "Drop Location", "Booking Value", "Ride Distance",
        ],
        low_memory=False,
    )
    ncr = ncr.loc[
        ncr["Booking Status"].astype(str).str.strip().str.lower().eq("completed")
    ].copy()
    ncr_rows = pd.DataFrame(
        {
            "city": "Delhi NCR",
            "service": _clean_text(ncr["Vehicle Type"]),
            "pickup_location": _clean_text(ncr["Pickup Location"]),
            "dropoff_location": _clean_text(ncr["Drop Location"]),
            "pickup_datetime": pd.to_datetime(
                ncr["Date"].astype(str) + " " + ncr["Time"].astype(str),
                errors="coerce",
            ),
            "distance_km": pd.to_numeric(ncr["Ride Distance"], errors="coerce"),
            "fare_inr": pd.to_numeric(ncr["Booking Value"], errors="coerce"),
        }
    )

    bengaluru = pd.read_csv(
        bengaluru_path,
        usecols=[
            "date", "time", "ride_status", "services", "source",
            "destination", "distance", "total_fare",
        ],
        low_memory=False,
    )
    bengaluru = bengaluru.loc[
        bengaluru["ride_status"].astype(str).str.strip().str.lower().eq("completed")
    ].copy()
    bengaluru_rows = pd.DataFrame(
        {
            "city": "Bengaluru",
            "service": _clean_text(bengaluru["services"]),
            "pickup_location": _clean_text(bengaluru["source"]),
            "dropoff_location": _clean_text(bengaluru["destination"]),
            "pickup_datetime": pd.to_datetime(
                bengaluru["date"].astype(str) + " " + bengaluru["time"].astype(str),
                errors="coerce",
            ),
            "distance_km": pd.to_numeric(bengaluru["distance"], errors="coerce"),
            "fare_inr": pd.to_numeric(bengaluru["total_fare"], errors="coerce"),
        }
    )

    trips = pd.concat([ncr_rows, bengaluru_rows], ignore_index=True)
    trips = trips.dropna(subset=["pickup_datetime", "distance_km", "fare_inr"])
    trips = trips.loc[
        trips["distance_km"].between(0.5, 100)
        & trips["fare_inr"].between(1, 100_000)
        & trips["pickup_location"].ne("Unknown")
        & trips["dropoff_location"].ne("Unknown")
        & trips["service"].ne("Unknown")
    ].copy()

    trips["pickup_hour"] = trips["pickup_datetime"].dt.hour.astype("int16")
    trips["distance_km"] = trips["distance_km"].astype("float32")
    trips["fare_inr"] = trips["fare_inr"].astype("float32")
    return trips.reset_index(drop=True)


def main() -> None:
    trips = load_india_data()
    if len(trips) < 100:
        raise ValueError(f"Only {len(trips)} usable India trips were found.")

    print(f"Usable completed trips: {len(trips):,}")
    for city, count in trips["city"].value_counts().items():
        print(f"  {city}: {count:,}")

    train_idx, test_idx = train_test_split(
        np.arange(len(trips)),
        test_size=0.20,
        random_state=42,
        stratify=trips["city"],
    )
    X_train = trips.loc[train_idx, FEATURES]
    X_test = trips.loc[test_idx, FEATURES]
    y_train = trips.loc[train_idx, "fare_inr"]
    y_test = trips.loc[test_idx, "fare_inr"]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=15,
                    max_categories=80,
                    sparse_output=False,
                    dtype=np.float32,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("numbers", "passthrough", NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    model = make_pipeline(
        preprocess,
        HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    )
    print("Training the India fare model ...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae_inr": float(mean_absolute_error(y_test, predictions)),
        "rmse_inr": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(test_idx)),
    }
    test_results = trips.loc[test_idx, ["city", "fare_inr"]].copy()
    test_results["prediction"] = predictions
    city_metrics = {}
    for city, group in test_results.groupby("city"):
        city_metrics[city] = {
            "mae_inr": float(mean_absolute_error(group["fare_inr"], group["prediction"])),
            "rmse_inr": float(np.sqrt(mean_squared_error(group["fare_inr"], group["prediction"]))),
            "r2": float(r2_score(group["fare_inr"], group["prediction"])),
            "test_rows": int(len(group)),
        }
    print(f"Test MAE : INR {metrics['mae_inr']:.2f}")
    print(f"Test RMSE: INR {metrics['rmse_inr']:.2f}")
    print(f"Test R2  : {metrics['r2']:.4f}")
    for city, result in city_metrics.items():
        print(
            f"{city} holdout: MAE INR {result['mae_inr']:.2f}, "
            f"R2 {result['r2']:.4f} ({result['test_rows']:,} trips)"
        )

    location_options = {}
    service_options = {}
    for city, group in trips.groupby("city"):
        location_counts = pd.concat(
            [group["pickup_location"], group["dropoff_location"]]
        ).value_counts()
        location_options[city] = location_counts.head(120).index.tolist()
        service_options[city] = sorted(group["service"].unique().tolist())

    artifact = {
        "model": model,
        "features": FEATURES,
        "target": "fare_inr",
        "currency": "INR",
        "training_rows": int(len(train_idx)),
        "cities": sorted(trips["city"].unique().tolist()),
        "location_options": location_options,
        "service_options": service_options,
        "metrics": metrics,
        "city_metrics": city_metrics,
        "training_sources": ["ncr_ride_bookings.csv", "rides_data.csv"],
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"Saved model to {MODEL_PATH}")
    print("Run `python app.py` to use the India fare estimator.")


if __name__ == "__main__":
    main()
