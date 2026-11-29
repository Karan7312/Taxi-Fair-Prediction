# India Ride Fare Estimator

This project trains a fare model from the India ride datasets in this folder and predicts fares in the VS Code terminal in Indian rupees. It currently covers Delhi NCR and Bengaluru; it is not a pan-India model.

## Data used

Training expects two CSV files beside the Python scripts:

- `ncr_ride_bookings.csv` — Delhi NCR bookings. Only completed trips with a fare and distance are used. [Original dataset page](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard).
- `rides_data.csv` — Bengaluru ride records. Only completed trips with a total fare and distance are used. [Original dataset page](https://www.kaggle.com/datasets/vishaldeoprasad/bangalore-rapido-ride-services-dataset).

Both India CSV files are included with this project so collaborators can retrain the model without downloading the data again. Keep their filenames unchanged. Before making the repository public or redistributing the data, check the dataset pages' licenses and attribution terms. The pre-trained India model is also included, so `app.py` can run immediately.

The model combines the two sources with a city label, ride type, pickup/drop-off area names, and pickup hour. Calendar date, weekday, and month are not model inputs. The fare target is `Booking Value` for Delhi NCR and `total_fare` for Bengaluru. All values are treated as INR. Trip distance is present in both files but is not used as a prediction input because it has almost no relationship with fares in these supplied records.

Only the two India source CSVs are used for retraining. The old NYC files and redundant CSV copies have been removed from the project folder.

## Set up on Windows

Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

```powershell
python train_model.py
```

Use the same Python environment for training and prediction. The exact package versions above are pinned because scikit-learn and NumPy models may not load safely across versions. If you train in another environment, retrain `india_fare_model.joblib` there before running `app.py`.

The script prints row counts and holdout MAE, RMSE, and R², then saves `india_fare_model.joblib`. It makes a random 80/20 train/test split while preserving each city's share.

On the supplied files, the current holdout result is MAE ₹273.92, RMSE ₹369.66, and R² 0.0013 overall. Per-city MAE is about ₹238.55 for Bengaluru and ₹291.02 for Delhi NCR. These low scores mean the supplied fields explain almost none of the fare variation; the trained model is suitable for demonstrating the workflow, not for dependable fare estimates.

## Run the app

In VS Code, open this project folder, choose **Terminal > New Terminal**, and run:

```powershell
python app.py
```

It asks you to choose a city and ride type, enter pickup and drop-off areas, and enter pickup time in 24-hour format such as `17:30`. It then prints a fare estimate. It does not ask for a date or require you to know the distance. The data has no coordinates or road-route information, so it cannot calculate or display a route distance.

## Important limits

- The supplied files cover Delhi NCR and Bengaluru in 2024. Calendar date is intentionally excluded from the prediction inputs, but a 2024-trained model still does not know current 2026 fare rates.
- The files contain area names but no coordinates. The app therefore asks for trip distance instead of pretending it can calculate road distance from place names.
- Estimates are historical learning results, not live Uber, Ola, Rapido, or taxi quotes. Fares can change with current rate cards, traffic, route, vehicle availability, and surge pricing.
- The model was trained only on the supplied Delhi NCR and Bengaluru datasets. It should not be used for Gujarat or another city without suitable local trips and retraining.
- Public ride datasets may be community-created or simulated. Check each dataset's original source and license before redistribution or making real-world claims.
- The current validation results are weak: fare and distance have almost no correlation in these files, and city-level R² is close to zero. Better quality trip data with real fare-setting factors is needed for a useful fare predictor.
