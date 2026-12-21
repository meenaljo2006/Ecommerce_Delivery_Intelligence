import json
from pathlib import Path
from datetime import date, time, datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from feature_engineering import (
    load_reference_data,
    build_order_features
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Delivery Risk Intelligence",
    page_icon="📦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]


# LOAD MODEL AND METADATA
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models/delivery_delay_model_v2.joblib"
    )

    with open(
        BASE_DIR / "models/model_metadata_v2.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()

FEATURES = metadata["features"]
THRESHOLD = metadata["threshold"]


# Extract categories learned during training
encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["encoder"]
)

states = [
    str(value)
    for value in encoder.categories_[0]
    if pd.notna(value)
]

categories = [
    str(value)
    for value in encoder.categories_[1]
    if pd.notna(value)
]

# HEADER
is_dark = st.context.theme.type == "dark"

header_bg = "#1E293B" if is_dark else "#0F172A"
header_border = "#334155" if is_dark else "#0F172A"

st.markdown(f"""
<div style="
    background-color: {header_bg};
    border: 1px solid {header_border};
    padding: 26px 30px;
    border-radius: 12px;
    margin-bottom: 24px;
">
    <h1 style="
        color: white;
        font-size: 36px;
        margin: 0;
        padding:0;
    ">
        Delivery Risk Intelligence
    </h1>
    <p style="
        color: #CBD5E1;
        margin: 1px 0 0 0;
    ">
        Predictive analytics for e-commerce logistics
    </p>
</div>
""", unsafe_allow_html=True)


# APPLICATION LAYOUT
navigation, content = st.columns(
    [1, 3.5],
    gap="large"
)

# CUSTOM NAVIGATION
with navigation:

    with st.container(border=True):

        st.markdown("### Navigation")

        mode = st.radio(
            "Assessment Mode",
            [
                "New Order Assessment",
                "Historical Order Assessment",
                "Batch Prediction",
                "Advanced What-if Analysis"
            ],
            label_visibility="collapsed"
        )

        
        st.markdown("**Analytics Report**")

        report_path = (
            Path(__file__).resolve().parents[1]
            / "dashboard"
            / "delivery_intelligence.pdf"
        )

        if report_path.exists():
            st.download_button(
                label="Download Power BI Report",
                data=report_path.read_bytes(),
                file_name="delivery_intelligence.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    with st.container(border=True):

        st.markdown("### Model Information")

        st.write("**Algorithm:** Logistic Regression")
        st.write("**Model Version:** 2")
        st.write(f"**Features:** {len(FEATURES)}")
        st.write(f"**Threshold:** {THRESHOLD:.0%}")

        st.caption(
            "Experimental model trained on historical "
            "Olist data. Not validated for live operations."
        )

with content:
    # AUTOMATED INFERENCE
    @st.cache_data
    def load_demo_orders():
        return pd.read_csv(
            BASE_DIR / "data/processed/inference_demo_orders.csv",
            dtype={"order_id": str}
        )


    def generate_predictions(orders):

        result = orders[["order_id"]].copy()

        class_index = list(model.classes_).index(1)

        probabilities = model.predict_proba(
            orders[FEATURES]
        )[:, class_index]

        result["delay_risk_score"] = probabilities

        result["predicted_status"] = np.where(
            probabilities >= THRESHOLD,
            "Delayed",
            "On-Time"
        )

        return result


    # Load historical features for automated modes

    if mode in [
        "Historical Order Assessment",
        "Batch Prediction"
    ]:

        if not (
            BASE_DIR / "data/processed/inference_demo_orders.csv"
        ).exists():

            st.error(
                "Inference dataset is missing. "
                "Run app/prepare_demo_data.py first."
            )

            st.stop()

        demo_orders = load_demo_orders()

    # NEW ORDER ASSESSMENT
    @st.cache_data
    def load_references():
        return load_reference_data()


    if mode == "New Order Assessment":

        st.header("New Order Assessment")

        st.caption(
            "Automatically calculate delivery risk features "
            "using product, seller and location records."
        )

        st.info(
            "Supports one product and one seller per order. "
            "Multiple quantities of the same product are allowed."
        )

        reference = load_references()

        products = reference["products"]
        sellers = reference["sellers"]

        # PRODUCT AND SELLER

        col1, col2 = st.columns(2)

        with col1:

            product_id = st.selectbox(
                "Product ID",
                products.index.tolist()
            )

        with col2:

            seller_id = st.selectbox(
                "Seller ID",
                sellers.index.tolist()
            )

        product = products.loc[product_id]

        seller = sellers.loc[seller_id]

        st.caption(
            f"Product category: "
            f"{product['product_category_name_english']}"
            f" | Seller state: {seller['seller_state']}"
        )

        # CUSTOMER LOCATION

        customer_zip = st.text_input(
            "Customer ZIP Code Prefix",
            placeholder="Enter 5-digit Brazilian ZIP prefix"
        )

        possible_states = []

        if len(customer_zip.strip()) == 5 and customer_zip.strip().isdigit():

            possible_states = reference["customer_states"].get(
                int(customer_zip),
                []
            )

        if len(possible_states) == 1:

            customer_state = possible_states[0]

            st.info(
                f"Customer state automatically identified: "
                f"{customer_state}"
            )

        else:

            customer_state = st.selectbox(
                "Customer State",
                possible_states or states
            )

        # ORDER INPUTS

        col1, col2, col3 = st.columns(3)

        with col1:

            item_count = st.number_input(
                "Quantity",
                min_value=1,
                value=1
            )

        with col2:

            order_value = st.number_input(
                "Total Order Value (BRL)",
                min_value=0.0,
                value=150.0
            )

        with col3:

            freight_cost = st.number_input(
                "Total Freight Cost (BRL)",
                min_value=0.0,
                value=20.0
            )

        # ORDER TIMELINE

        col1, col2, col3 = st.columns(3)

        with col1:

            purchase_date = st.date_input(
                "Purchase Date",
                value=date(2018, 7, 10)
            )

            purchase_time = st.time_input(
                "Purchase Time",
                value=time(10, 0)
            )

        with col2:

            approval_date = st.date_input(
                "Approval Date",
                value=date(2018, 7, 10)
            )

            approval_time = st.time_input(
                "Approval Time",
                value=time(12, 0)
            )

        with col3:

            estimated_date = st.date_input(
                "Estimated Delivery Date",
                value=date(2018, 7, 25)
            )

        # PREDICTION

        if st.button(
            "Assess Delivery Risk",
            type="primary",
            use_container_width=True
        ):

            if (
                len(customer_zip.strip()) != 5
                or not customer_zip.strip().isdigit()
            ):

                st.error("Enter a valid 5-digit ZIP code prefix.")
                st.stop()

            purchase = datetime.combine(
                purchase_date,
                purchase_time
            )

            approval = datetime.combine(
                approval_date,
                approval_time
            )

            if not (
                date(2016, 1, 1) <= approval_date <= date(2018, 12, 31)
            ):
                st.warning(
                    "This order is outside the historical data period. "
                    "Seller history may be unavailable or outdated, "
                    "and model performance is not validated."
                )

            try:

                input_data = build_order_features(
                    reference=reference,
                    product_id=product_id,
                    seller_id=seller_id,
                    customer_zip=customer_zip,
                    customer_state=customer_state,
                    item_count=item_count,
                    total_order_value=order_value,
                    total_freight_cost=freight_cost,
                    purchase=purchase,
                    approval=approval,
                    estimated_date=estimated_date,
                    known_categories=categories,
                    feature_names=FEATURES
                )

            except ValueError as error:
                st.error(str(error))
                st.stop()

            # Show generated information

            st.divider()
            st.subheader("Automatically Calculated Features")

            row = input_data.iloc[0]

            distance = row["avg_shipping_distance_km"]
            history = row["avg_seller_historical_orders"]
            delay_rate = row["avg_seller_delay_rate"]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Shipping Distance",
                f"{distance:.2f} km"
                if pd.notna(distance)
                else "Unavailable"
            )

            col2.metric(
                "Historical Seller Orders",
                f"{history:.0f}"
                if pd.notna(history)
                else "Unavailable"
            )

            col3.metric(
                "Historical Seller Delay Rate",
                f"{delay_rate:.2%}"
                if pd.notna(delay_rate)
                else "Unavailable"
            )

            if input_data.isna().any().any():

                st.info(
                    "Some features are unavailable. "
                    "The trained preprocessing pipeline "
                    "will handle these missing values."
                )

            with st.expander("View All 23 Model Features"):

                st.dataframe(
                    input_data.T.rename(
                        columns={0: "Value"}
                    )
                )

            # Generate prediction

            class_index = list(model.classes_).index(1)

            probability = model.predict_proba(
                input_data
            )[0][class_index]

            is_delayed = probability >= THRESHOLD

            st.divider()
            st.header("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Delay Risk",
                f"{probability:.2%}"
            )

            col2.metric(
                "Decision Threshold",
                f"{THRESHOLD:.0%}"
            )

            col3.metric(
                "Predicted Status",
                "Delayed" if is_delayed else "On-Time"
            )

            st.progress(float(probability))

            if is_delayed:

                st.warning(
                    "Elevated delivery risk. "
                    "Additional monitoring suggested."
                )

            else:

                st.success(
                    "Predicted on-time delivery."
                )

            st.caption(
                "Experimental model estimate based on "
                "historical data, not a guarantee."
            )

        st.stop()

    # HISTORICAL ORDER ASSESSMENT
    if mode == "Historical Order Assessment":

        st.header("Historical Order Assessment")

        st.caption(
            "Replay historical orders using their "
            "previously engineered model features."
        )

        order_id = st.selectbox(
            "Select Order ID",
            demo_orders["order_id"].tolist()
        )

        selected_order = demo_orders[
            demo_orders["order_id"] == order_id
        ]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Order Value (BRL)",
                f"{selected_order['total_order_value'].iloc[0]:.2f}"
            )

        with col2:
            st.metric(
                "Customer State",
                selected_order["customer_state"].iloc[0]
            )

        with col3:
            st.metric(
                "Estimated Delivery Days",
                int(selected_order["estimated_delivery_days"].iloc[0])
            )

        with st.expander("View Automatically Retrieved Features"):

            st.dataframe(
                selected_order[FEATURES].T.rename(
                    columns={selected_order.index[0]: "Value"}
                )
            )

        result = generate_predictions(selected_order)

        risk = result["delay_risk_score"].iloc[0]

        status = result["predicted_status"].iloc[0]

        st.divider()
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Estimated Delay Risk", f"{risk:.2%}")
        col2.metric("Decision Threshold", f"{THRESHOLD:.0%}")
        col3.metric("Predicted Status", status)

        st.progress(float(risk))

        if risk >= THRESHOLD:
            st.warning("Elevated risk — additional monitoring suggested.")
        else:
            st.success("Predicted on-time delivery.")

        st.stop()


    # BATCH PREDICTION
    if mode == "Batch Prediction":

        st.header("Batch Delivery Risk Assessment")

        st.caption(
            "Upload historical order IDs to assess multiple "
            "orders using stored model features."
        )

        # Downloadable example CSV

        sample = demo_orders[["order_id"]].head(20)

        st.download_button(
            "Download Sample Orders CSV",
            data=sample.to_csv(index=False),
            file_name="sample_orders.csv",
            mime="text/csv"
        )

        uploaded = st.file_uploader(
            "Upload Order IDs CSV",
            type=["csv"]
        )

        if uploaded is not None:

            uploaded_orders = pd.read_csv(
                uploaded,
                dtype={"order_id": str}
            )

            if "order_id" not in uploaded_orders.columns:
                st.error("CSV must contain an order_id column.")
                st.stop()

            requested_ids = (
                uploaded_orders["order_id"]
                .dropna()
                .str.strip()
                .drop_duplicates()
            )

            matched = demo_orders[
                demo_orders["order_id"].isin(requested_ids)
            ]

            missing = set(requested_ids) - set(matched["order_id"])

            if missing:
                st.warning(
                    f"{len(missing)} order IDs were not found."
                )

            if matched.empty:
                st.error("No matching historical orders found.")
                st.stop()

            results = generate_predictions(matched)

            results = results.sort_values(
                "delay_risk_score",
                ascending=False
            )

            flagged = (
                results["predicted_status"] == "Delayed"
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric("Orders Assessed", len(results))
            col2.metric("Flagged Orders", flagged)
            col3.metric(
                "Predicted On-Time",
                len(results) - flagged
            )

            st.dataframe(
                results.style.format({
                    "delay_risk_score": "{:.2%}"
                }),
                use_container_width=True
            )

            st.download_button(
                "Download Prediction Results",
                data=results.to_csv(index=False),
                file_name="batch_predictions.csv",
                mime="text/csv"
            )

        st.stop()

    # INPUT FORM
    with st.form("prediction_form"):

        # ORDER DETAILS
        st.subheader("1. Order Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            item_count = st.number_input(
                "Number of Items",
                min_value=1,
                value=1
            )

            total_order_value = st.number_input(
                "Total Order Value (BRL)",
                min_value=0.0,
                value=150.0
            )

        with col2:
            unique_products = st.number_input(
                "Unique Products",
                min_value=1,
                value=1
            )

            total_freight_cost = st.number_input(
                "Total Freight Cost (BRL)",
                min_value=0.0,
                value=20.0
            )

        with col3:
            seller_count = st.number_input(
                "Number of Sellers",
                min_value=1,
                value=1
            )

            customer_state = st.selectbox(
                "Customer State",
                states
            )

        st.divider()

        # PRODUCT DETAILS
        st.subheader("2. Product Details")

        product_category = st.selectbox(
            "Product Category",
            categories
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            avg_product_weight = st.number_input(
                "Average Weight (g)",
                min_value=0.0,
                value=1000.0
            )

        with col2:
            avg_product_length = st.number_input(
                "Average Length (cm)",
                min_value=0.0,
                value=30.0
            )

        with col3:
            avg_product_height = st.number_input(
                "Average Height (cm)",
                min_value=0.0,
                value=15.0
            )

        with col4:
            avg_product_width = st.number_input(
                "Average Width (cm)",
                min_value=0.0,
                value=20.0
            )

        st.divider()

        # ORDER TIMELINE
        st.subheader("3. Order Timeline")

        col1, col2, col3 = st.columns(3)

        with col1:
            purchase_date = st.date_input(
                "Order Purchase Date",
                value=date(2018, 7, 10)
            )

            purchase_time = st.time_input(
                "Order Purchase Time",
                value=time(10, 0)
            )

        with col2:
            approval_date = st.date_input(
                "Order Approval Date",
                value=date(2018, 7, 10)
            )

            approval_time = st.time_input(
                "Order Approval Time",
                value=time(12, 0)
            )

        with col3:
            estimated_date = st.date_input(
                "Estimated Delivery Date",
                value=date(2018, 7, 25)
            )

        st.divider()

        # SHIPPING FEATURES
        st.subheader("4. Shipping Details")

        st.caption(
            "Distances represent approximate straight-line "
            "distances between sellers and the customer."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            avg_shipping_distance_km = st.number_input(
                "Average Shipping Distance (km)",
                min_value=0.0,
                value=450.0
            )

        with col2:
            max_shipping_distance_km = st.number_input(
                "Maximum Shipping Distance (km)",
                min_value=0.0,
                value=450.0
            )

        with col3:
            same_state_percentage = st.slider(
                "Same-State Shipping Routes (%)",
                min_value=0,
                max_value=100,
                value=0
            )

        distance_unknown = st.checkbox(
            "Shipping distances are unavailable"
        )

        st.divider()

        # SELLER HISTORY
        st.subheader("5. Historical Seller Performance")

        st.caption(
            "Use seller history available before order approval. "
            "Do not include future delivery outcomes."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            avg_seller_delay_percentage = st.number_input(
                "Average Seller Delay Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=5.0
            )

        with col2:
            max_seller_delay_percentage = st.number_input(
                "Maximum Seller Delay Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=5.0
            )

        with col3:
            avg_seller_historical_orders = st.number_input(
                "Average Historical Seller Orders",
                min_value=0.0,
                value=100.0
            )

        history_unknown = st.checkbox(
            "Seller historical performance is unavailable"
        )

        submitted = st.form_submit_button(
            "Predict Delivery Risk",
            type="primary",
            use_container_width=True
        )


    # FEATURE ENGINEERING AND PREDICTION
    if submitted:

        purchase = datetime.combine(
            purchase_date,
            purchase_time
        )

        approval = datetime.combine(
            approval_date,
            approval_time
        )

        # Input validation
        errors = []

        if approval < purchase:
            errors.append(
                "Approval cannot occur before purchase."
            )

        if estimated_date < approval_date:
            errors.append(
                "Estimated delivery cannot be before approval."
            )

        if unique_products > item_count:
            errors.append(
                "Unique products cannot exceed item count."
            )

        if seller_count > item_count:
            errors.append(
                "Seller count cannot exceed item count."
            )

        if not distance_unknown:
            if avg_shipping_distance_km > max_shipping_distance_km:
                errors.append(
                    "Maximum distance must be at least the average distance."
                )

            if seller_count == 1:
                if not np.isclose(
                    avg_shipping_distance_km,
                    max_shipping_distance_km
                ):
                    errors.append(
                        "For one seller, average and maximum distances "
                        "must be equal."
                    )

        if seller_count == 1 and same_state_percentage not in (0, 100):
            errors.append(
                "For a single seller, same-state percentage "
                "must be 0 or 100."
            )

        if not history_unknown:
            if avg_seller_delay_percentage > max_seller_delay_percentage:
                errors.append(
                    "Maximum seller delay rate must be at least "
                    "the average rate."
                )

            if seller_count == 1:
                if not np.isclose(
                    avg_seller_delay_percentage,
                    max_seller_delay_percentage
                ):
                    errors.append(
                        "For one seller, average and maximum delay "
                        "rates must be equal."
                    )

            if avg_seller_historical_orders == 0:
                errors.append(
                    "If historical orders are unavailable, "
                    "select the unknown seller history option."
                )

        if errors:
            for error in errors:
                st.error(error)

            st.stop()

        # Temporal features — same as training
        order_hour = purchase.hour

        order_day_of_week = purchase.weekday()

        order_month = purchase.month

        is_weekend = int(order_day_of_week >= 5)

        estimated_delivery_days = (
            estimated_date - approval_date
        ).days

        approval_duration_hours = (
            approval - purchase
        ).total_seconds() / 3600

        # Convert percentages to ratios
        same_state_seller_ratio = (
            same_state_percentage / 100
        )

        avg_seller_delay_rate = (
            avg_seller_delay_percentage / 100
        )

        max_seller_delay_rate = (
            max_seller_delay_percentage / 100
        )

        # Missing values — handled by saved pipeline
        if distance_unknown:
            avg_shipping_distance_km = np.nan
            max_shipping_distance_km = np.nan

        if history_unknown:
            avg_seller_delay_rate = np.nan
            max_seller_delay_rate = np.nan
            avg_seller_historical_orders = np.nan

        # Create model input
        input_data = pd.DataFrame([{
            "item_count": item_count,
            "unique_products": unique_products,
            "seller_count": seller_count,
            "total_order_value": total_order_value,
            "total_freight_cost": total_freight_cost,
            "avg_product_weight": avg_product_weight,
            "avg_product_length": avg_product_length,
            "avg_product_height": avg_product_height,
            "avg_product_width": avg_product_width,
            "order_hour": order_hour,
            "order_day_of_week": order_day_of_week,
            "order_month": order_month,
            "is_weekend": is_weekend,
            "estimated_delivery_days": estimated_delivery_days,
            "approval_duration_hours": approval_duration_hours,
            "avg_shipping_distance_km": avg_shipping_distance_km,
            "max_shipping_distance_km": max_shipping_distance_km,
            "same_state_seller_ratio": same_state_seller_ratio,
            "avg_seller_delay_rate": avg_seller_delay_rate,
            "max_seller_delay_rate": max_seller_delay_rate,
            "avg_seller_historical_orders":
                avg_seller_historical_orders,
            "customer_state": customer_state,
            "product_category": product_category
        }])

        # Maintain exact training feature order
        input_data = input_data[FEATURES]

        # Get probability for delayed class (1)
        delayed_index = list(model.classes_).index(1)

        probability = model.predict_proba(
            input_data
        )[0][delayed_index]

        predicted_delayed = int(
            probability >= THRESHOLD
        )

        st.divider()
        st.header("Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Estimated Delay Risk",
                f"{probability:.2%}"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{THRESHOLD:.0%}"
            )

        with col3:
            st.metric(
                "Predicted Status",
                "Delayed" if predicted_delayed else "On-Time"
            )

        st.progress(float(probability))

        if predicted_delayed:
            st.warning(
                "Elevated delivery risk. This order may benefit "
                "from additional monitoring."
            )

        else:
            st.success(
                "The model predicts an on-time delivery."
            )

        st.caption(
            "This score is a model estimate, not a guarantee. "
            "Predictive performance is limited, and the model "
            "has not been validated for live operations."
        )

        with st.expander("View Generated Model Features"):
            st.dataframe(
                input_data.T.rename(columns={0: "Value"})
            )

        st.download_button(
            "Download Prediction",
            data=input_data.assign(
                delay_risk_score=probability,
                predicted_delayed=predicted_delayed
            ).to_csv(index=False),
            file_name="delivery_risk_prediction.csv",
            mime="text/csv"
        )