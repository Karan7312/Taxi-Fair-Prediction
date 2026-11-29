"""Interactive terminal app for the India ride-fare model."""
from datetime import datetime
import os
from pathlib import Path

# The interactive predictor is lightweight; avoid loky's Windows physical-core probe.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "india_fare_model.joblib"


def choose_number(label: str, options: list[str]) -> str:
    print(f"\n{label}")
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")
    while True:
        answer = input(f"Choose a number (1-{len(options)}): ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print("Please enter one of the listed numbers.")


def ask_location(label: str, known_locations: list[str]) -> str:
    print(f"\n{label} - common areas in this dataset:")
    for location in known_locations[:12]:
        print(f"  - {location}")
    print("Enter an area name exactly as shown when possible.")
    while True:
        answer = input(f"{label}: ").strip()
        if answer:
            match = next(
                (loc for loc in known_locations if loc.casefold() == answer.casefold()),
                None,
            )
            if match:
                return match
            print(
                "That area is not in the model's common locations. "
                "It can still estimate, but accuracy may be lower."
            )
            return "__not_listed__"
        print("Please enter an area name.")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run `python train_model.py` first."
        )

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    print("INDIA RIDE FARE ESTIMATOR")
    print("Historical learning estimate only; not a live taxi quote.")
    print(
        "The current dataset has weak fare prediction accuracy. "
        "Use the result as a project demonstration.\n"
    )

    city = choose_number("Choose your city / region:", artifact["cities"])
    service = choose_number(
        "Choose the ride type:", artifact["service_options"][city]
    )
    locations = artifact["location_options"][city]
    pickup = ask_location("Pickup area", locations)
    dropoff = ask_location("Drop-off area", locations)

    while True:
        time_text = input("\nPickup time (24-hour HH:MM, for example 17:30): ").strip()
        try:
            pickup_hour = datetime.strptime(time_text, "%H:%M").hour
            break
        except ValueError:
            print("Enter time in 24-hour HH:MM format, such as 08:15 or 17:30.")

    trip = pd.DataFrame(
        [
            {
                "city": city,
                "service": service,
                "pickup_location": pickup,
                "dropoff_location": dropoff,
                "pickup_hour": pickup_hour,
            }
        ]
    )
    prediction = max(0.0, float(model.predict(trip)[0]))
    print(f"\nEstimated historical fare: INR {prediction:,.2f}")

    metrics = artifact["city_metrics"].get(city, artifact["metrics"])
    print(
        f"This city's validation MAE was about INR {metrics['mae_inr']:,.2f}; "
        "individual estimates can be substantially off."
    )


if __name__ == "__main__":
    main()
