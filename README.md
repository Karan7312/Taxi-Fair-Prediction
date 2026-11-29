# India Ride Fare Estimator

This group project trains a fare model from India ride datasets and predicts fares in the VS Code terminal in Indian rupees. It currently covers Delhi NCR and Bengaluru; it is not a pan-India model.

## Data

- `ncr_ride_bookings.csv` contains Delhi NCR bookings. The trainer uses completed rides with a fare and distance. [Dataset page](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard)
- `rides_data.csv` contains Bengaluru ride records. The trainer uses completed rides with a total fare and distance. [Dataset page](https://www.kaggle.com/datasets/vishaldeoprasad/bangalore-rapido-ride-services-dataset)

Both CSVs are included so group members can retrain the model. Keep their filenames unchanged. Before making this repository public or redistributing the data, check the dataset licenses and attribution terms.

The model uses city, ride type, pickup and drop-off areas, and pickup hour. It does not use calendar date or trip distance. The fare target is `Booking Value` for Delhi NCR and `total_fare` for Bengaluru; values are treated as INR. The old NYC dataset and model are not used.

## Set up on Windows

Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the same Python environment for training and prediction. Package versions are pinned because scikit-learn and NumPy models may not load safely across versions.

## Train the model

```powershell
python train_model.py
```

The script trains on completed rides, prints holdout MAE, RMSE, and R², and saves `india_fare_model.joblib`. It uses a random 80/20 train/test split while preserving each city's share.

On the included data, the current holdout result is MAE INR 273.92, RMSE INR 369.66, and R² 0.0013 overall. Per-city MAE is about INR 238.55 for Bengaluru and INR 291.02 for Delhi NCR. These weak scores mean the model is for demonstrating the workflow, not dependable fare estimates.

## Predict a fare

In VS Code, open this project folder and choose **Terminal > New Terminal**. Run:

```powershell
python app.py
```

Choose a city and ride type, enter pickup and drop-off areas, and enter pickup time in 24-hour format such as `17:30`. The program prints a fare estimate. It does not ask for a date or distance. The datasets have area names but no coordinates or road-route information, so the program cannot calculate or display route distance.

## Limits

- The supplied files cover Delhi NCR and Bengaluru in 2024. The model does not know current fare rates.
- Estimates are historical learning results, not live Uber, Ola, Rapido, or taxi quotes. Fares can vary with current rates, traffic, route, vehicle availability, and surge pricing.
- The model should not be used for Gujarat or another city without suitable local trip data and retraining.
- Public ride datasets may be community-created or simulated. Check the original source and license before redistribution or real-world use.
