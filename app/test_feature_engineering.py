import json
import joblib
import numpy as np
import pandas as pd

from feature_engineering import (
    BASE_DIR,
    RAW,
    load_reference_data,
    build_order_features
)

reference = load_reference_data()

model = joblib.load(
    BASE_DIR / "models/delivery_delay_model_v2.joblib"
)

with open(BASE_DIR / "models/model_metadata_v2.json") as f:
    metadata = json.load(f)

features = metadata["features"]

encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["encoder"]
)

categories = encoder.categories_[1].tolist()

# Previously engineered test features

expected = pd.read_csv(
    BASE_DIR / "data/processed/inference_demo_orders.csv"
).set_index("order_id")

data = pd.read_csv(
    BASE_DIR / "data/processed/enhanced_orders.csv"
)

items = pd.read_csv(
    RAW / "olist_order_items_dataset.csv"
)

customers = pd.read_csv(
    RAW / "olist_customers_dataset.csv"
)

# Select single-item orders

single_items = items[
    ~items["order_id"].duplicated(keep=False)
]

test = data.merge(
    single_items[
        ["order_id", "product_id", "seller_id", "price",
         "freight_value"]
    ],
    on="order_id"
).merge(
    customers[
        ["customer_id", "customer_zip_code_prefix"]
    ],
    on="customer_id"
)

test = test[
    test["order_id"].isin(expected.index)
]

test = test.sample(
    n=min(50, len(test)),
    random_state=42
)

matches = dict.fromkeys(features, 0)

actual_rows = []
expected_rows = []

for _, row in test.iterrows():

    generated = build_order_features(
        reference=reference,
        product_id=row["product_id"],
        seller_id=row["seller_id"],
        customer_zip=row["customer_zip_code_prefix"],
        customer_state=row["customer_state"],
        item_count=1,
        total_order_value=row["price"],
        total_freight_cost=row["freight_value"],
        purchase=row["order_purchase_timestamp"],
        approval=row["order_approved_at"],
        estimated_date=row["order_estimated_delivery_date"],
        known_categories=categories,
        feature_names=features
    )

    actual_row = generated.iloc[0]

    expected_row = expected.loc[row["order_id"], features]

    for feature in features:

        actual_value = actual_row[feature]
        expected_value = expected_row[feature]

        if pd.isna(actual_value) and pd.isna(expected_value):
            match = True

        elif pd.isna(actual_value) or pd.isna(expected_value):
            match = False

        elif feature in metadata["numerical_features"]:
            match = np.isclose(
                float(actual_value),
                float(expected_value),
                atol=1e-6
            )

        else:
            match = actual_value == expected_value

        matches[feature] += int(match)

    actual_rows.append(actual_row)
    expected_rows.append(expected_row)


# Display feature consistency

report = pd.DataFrame({
    "Feature": features,
    "Match Rate (%)": [
        matches[f] / len(test) * 100
        for f in features
    ]
})

print("\nOrders tested:", len(test))
print(report.to_string(index=False))

# Compare model predictions

class_index = list(model.classes_).index(1)

actual_scores = model.predict_proba(
    pd.DataFrame(actual_rows)[features]
)[:, class_index]

expected_scores = model.predict_proba(
    pd.DataFrame(expected_rows)[features]
)[:, class_index]

print(
    "\nPrediction Match Rate:",
    np.isclose(
        actual_scores,
        expected_scores,
        atol=1e-6
    ).mean() * 100
)

print(
    "Maximum Probability Difference:",
    np.max(abs(actual_scores - expected_scores))
)