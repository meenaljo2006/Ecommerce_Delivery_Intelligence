from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW = BASE_DIR / "data/raw"

# LOAD REFERENCE DATA
def load_reference_data(use_deployment=True):

    deployment = BASE_DIR / "data/deployment"

    if use_deployment and deployment.exists():

        required = [
            "products.csv",
            "sellers.csv",
            "geo_lookup.csv",
            "seller_history.csv",
            "customer_states.csv"
        ]

        if all(
            (deployment / name).exists()
            for name in required
        ):

            customer_states = pd.read_csv(
                deployment / "customer_states.csv"
            ).groupby(
                "zip_code"
            )["state"].agg(list).to_dict()

            return {
                "products": pd.read_csv(
                    deployment / "products.csv"
                ).set_index("product_id"),

                "sellers": pd.read_csv(
                    deployment / "sellers.csv"
                ).set_index("seller_id"),

                "geo": pd.read_csv(
                    deployment / "geo_lookup.csv"
                ).set_index("geolocation_zip_code_prefix"),

                "seller_history": pd.read_csv(
                    deployment / "seller_history.csv",
                    parse_dates=[
                        "order_delivered_customer_date"
                    ]
                ),

                "customer_states": customer_states
            }

    products = pd.read_csv(
        RAW / "olist_products_dataset.csv"
    )

    sellers = pd.read_csv(
        RAW / "olist_sellers_dataset.csv"
    )

    customers = pd.read_csv(
        RAW / "olist_customers_dataset.csv"
    )

    items = pd.read_csv(
        RAW / "olist_order_items_dataset.csv"
    )

    geo = pd.read_csv(
        RAW / "olist_geolocation_dataset.csv"
    )

    translations = pd.read_csv(
        RAW / "product_category_name_translation.csv"
    )

    orders = pd.read_csv(
        BASE_DIR / "data/processed/cleaned_orders.csv",
        usecols=[
            "order_id",
            "order_delivered_customer_date",
            "is_delayed"
        ],
        parse_dates=["order_delivered_customer_date"]
    )

    # Clean geolocation data — same as training

    geo = geo.drop_duplicates()

    geo = geo[
        geo["geolocation_lat"].between(-35, 6)
        &
        geo["geolocation_lng"].between(-75, -30)
    ]

    geo_lookup = geo.groupby(
        "geolocation_zip_code_prefix"
    ).agg(
        latitude=("geolocation_lat", "median"),
        longitude=("geolocation_lng", "median")
    )

    # Map postal codes to known customer states

    customer_states = customers.groupby(
        "customer_zip_code_prefix"
    )["customer_state"].agg(
        lambda values: sorted(values.dropna().unique())
    ).to_dict()

    # Prepare seller historical records

    seller_history = items[
        ["order_id", "seller_id"]
    ].drop_duplicates().merge(
        orders,
        on="order_id",
        how="inner",
        validate="many_to_one"
    )

    seller_history = seller_history.dropna(
        subset=["order_delivered_customer_date", "is_delayed"]
    )

    # Product category translation

    products = products.merge(
        translations,
        on="product_category_name",
        how="left",
        validate="many_to_one"
    )

    return {
        "products": products.set_index("product_id"),
        "sellers": sellers.set_index("seller_id"),
        "geo": geo_lookup,
        "seller_history": seller_history,
        "customer_states": customer_states
    }

# SHIPPING DISTANCE
def haversine_distance(lat1, lon1, lat2, lon2):

    R = 6371

    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return R * 2 * np.arcsin(np.sqrt(a))


def get_coordinates(zip_code, geo_lookup):

    zip_code = int(zip_code)

    if zip_code not in geo_lookup.index:
        return np.nan, np.nan

    location = geo_lookup.loc[zip_code]

    return (
        location["latitude"],
        location["longitude"]
    )


# TIME-AWARE SELLER HISTORY
def get_seller_history(
    seller_id,
    approval,
    seller_history
):

    historical = seller_history[
        (seller_history["seller_id"] == seller_id)
        &
        (
            seller_history["order_delivered_customer_date"]
            < approval
        )
    ]

    historical_orders = len(historical)

    if historical_orders == 0:
        return np.nan, np.nan

    historical_delay_rate = historical["is_delayed"].mean()

    return (
        historical_orders,
        historical_delay_rate
    )

# GENERATE MODEL FEATURES
def build_order_features(
    reference,
    product_id,
    seller_id,
    customer_zip,
    customer_state,
    item_count,
    total_order_value,
    total_freight_cost,
    purchase,
    approval,
    estimated_date,
    known_categories,
    feature_names
):

    purchase = pd.Timestamp(purchase)
    approval = pd.Timestamp(approval)
    estimated_date = pd.Timestamp(estimated_date)

    if approval < purchase:
        raise ValueError(
            "Approval cannot occur before purchase."
        )

    if estimated_date.normalize() < approval.normalize():
        raise ValueError(
            "Estimated delivery cannot be before approval."
        )

    if item_count < 1:
        raise ValueError(
            "Item count must be at least one."
        )

    # Product and seller details

    product = reference["products"].loc[product_id]

    seller = reference["sellers"].loc[seller_id]

    seller_state = seller["seller_state"]

    seller_zip = seller["seller_zip_code_prefix"]

    # Product category

    english_category = product["product_category_name_english"]

    original_category = product["product_category_name"]

    if pd.notna(english_category) and english_category in known_categories:
        category = english_category

    elif pd.notna(original_category) and original_category in known_categories:
        category = original_category

    elif pd.notna(english_category):
        category = english_category

    else:
        category = "Unknown"

    # Geographical features

    customer_lat, customer_lng = get_coordinates(
        customer_zip,
        reference["geo"]
    )

    seller_lat, seller_lng = get_coordinates(
        seller_zip,
        reference["geo"]
    )

    distance = haversine_distance(
        customer_lat,
        customer_lng,
        seller_lat,
        seller_lng
    )

    same_state = int(
        customer_state == seller_state
    )

    # Historical seller features

    historical_orders, historical_rate = get_seller_history(
        seller_id,
        approval,
        reference["seller_history"]
    )

    # Generate all 23 features

    features = {

        "item_count": item_count,
        "unique_products": 1,
        "seller_count": 1,

        "total_order_value": total_order_value,
        "total_freight_cost": total_freight_cost,

        "avg_product_weight": product["product_weight_g"],
        "avg_product_length": product["product_length_cm"],
        "avg_product_height": product["product_height_cm"],
        "avg_product_width": product["product_width_cm"],

        "order_hour": purchase.hour,
        "order_day_of_week": purchase.dayofweek,
        "order_month": purchase.month,
        "is_weekend": int(purchase.dayofweek >= 5),

        "estimated_delivery_days": (
            estimated_date.normalize()
            - approval.normalize()
        ).days,

        "approval_duration_hours": (
            approval - purchase
        ).total_seconds() / 3600,

        "avg_shipping_distance_km": distance,
        "max_shipping_distance_km": distance,

        "same_state_seller_ratio": same_state,

        "avg_seller_delay_rate": historical_rate,
        "max_seller_delay_rate": historical_rate,

        "avg_seller_historical_orders": historical_orders,

        "customer_state": customer_state,
        "product_category": category
    }

    return pd.DataFrame([features])[feature_names]