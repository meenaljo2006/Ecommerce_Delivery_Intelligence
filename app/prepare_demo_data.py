import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

# Load model and metadata
model = joblib.load(
    BASE_DIR / "models/delivery_delay_model_v2.joblib"
)

with open(BASE_DIR / "models/model_metadata_v2.json") as f:
    metadata = json.load(f)

features = metadata["features"]

# Load processed data
data = pd.read_csv(
    BASE_DIR / "data/processed/enhanced_orders.csv"
)

predictions = pd.read_csv(
    BASE_DIR / "data/processed/delivery_risk_predictions.csv"
)

# Recreate temporal features
purchase = pd.to_datetime(data["order_purchase_timestamp"])
approval = pd.to_datetime(data["order_approved_at"])
estimated = pd.to_datetime(data["order_estimated_delivery_date"])

data["order_hour"] = purchase.dt.hour
data["order_day_of_week"] = purchase.dt.dayofweek
data["order_month"] = purchase.dt.month
data["is_weekend"] = (purchase.dt.dayofweek >= 5).astype(int)

data["estimated_delivery_days"] = (
    estimated.dt.normalize() -
    approval.dt.normalize()
).dt.days

data["approval_duration_hours"] = (
    approval - purchase
).dt.total_seconds() / 3600

# Select historical test orders only
demo = predictions[
    ["order_id", "delay_risk_score", "predicted_delayed"]
].merge(
    data,
    on="order_id",
    how="inner",
    validate="one_to_one"
)

assert len(demo) == len(predictions), "Missing orders"

# Inference consistency test
class_index = list(model.classes_).index(1)

scores = model.predict_proba(
    demo[features]
)[:, class_index]

classes = (
    scores >= metadata["threshold"]
).astype(int)

score_matches = np.isclose(
    scores,
    demo["delay_risk_score"],
    atol=1e-6,
    rtol=0
)

class_matches = (
    classes == demo["predicted_delayed"].to_numpy()
)

print("Orders:", len(demo))
print("Score match rate:", score_matches.mean() * 100)
print("Class match rate:", class_matches.mean() * 100)

if not score_matches.all() or not class_matches.all():
    raise ValueError(
        "Predictions do not match notebook results. "
        "Check model and feature consistency."
    )

# Export only order IDs and model input features
output = demo[["order_id"] + features].copy()

output_path = (
    BASE_DIR / "data/processed/inference_demo_orders.csv"
)

output.to_csv(output_path, index=False)

print("Inference dataset:", output.shape)
print("Saved to:", output_path)