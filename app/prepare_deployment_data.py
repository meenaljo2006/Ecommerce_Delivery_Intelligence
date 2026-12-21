import pandas as pd

from feature_engineering import (
    BASE_DIR,
    load_reference_data
)

# Generate reference tables from original raw data
reference = load_reference_data(use_deployment=False)

output = BASE_DIR / "data/deployment"

output.mkdir(parents=True, exist_ok=True)

# Products
reference["products"][
    [
        "product_category_name",
        "product_category_name_english",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm"
    ]
].reset_index().to_csv(
    output / "products.csv",
    index=False
)

# Sellers
reference["sellers"][
    [
        "seller_zip_code_prefix",
        "seller_state"
    ]
].reset_index().to_csv(
    output / "sellers.csv",
    index=False
)

# Preprocessed postal-code coordinates
reference["geo"].reset_index().to_csv(
    output / "geo_lookup.csv",
    index=False
)

# Historical seller outcomes
reference["seller_history"][
    [
        "seller_id",
        "order_delivered_customer_date",
        "is_delayed"
    ]
].to_csv(
    output / "seller_history.csv",
    index=False
)

# Postal code and state mapping
states = pd.DataFrame(
    [
        {"zip_code": zip_code, "state": state}
        for zip_code, state_list
        in reference["customer_states"].items()
        for state in state_list
    ]
)

states.to_csv(
    output / "customer_states.csv",
    index=False
)

print("Deployment data generated successfully.")