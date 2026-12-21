
# E-Commerce Delivery Intelligence

An end-to-end data science project for analysing e-commerce delivery performance, predicting delivery delays, and presenting business insights through interactive applications and Power BI reports. The project uses the Brazilian E-Commerce Public Dataset by Olist.

[Live Prediction Application](https://olist-delivery-intelligence.streamlit.app/) | [Power BI Report (PDF)](dashboard/delivery_intelligence.pdf) | [Original Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

## 1. Problem Statement

E-commerce companies handle thousands of orders across different locations, product categories and sellers. Delivering these orders within the promised time is important for maintaining customer satisfaction and efficient logistics operations.

However, not every order is delivered on time.

Delivery delays may be associated with several factors, including:

- Long distances between sellers and customers.
- Interstate shipping.
- Product size and weight.
- Historical seller performance.
- Order processing time.
- Estimated delivery duration.
- Changes in delivery patterns over time.

When a potential delay is identified too late, opportunities for early intervention may already have been lost. Historical delivery records help businesses understand past delivery performance. However, historical reporting alone cannot estimate the delivery risk of newly approved orders.

This project addresses two main questions:

1. What factors are associated with delivery delays?
2. Can information available at order approval help estimate delivery delay risk?

## 2. Proposed Solution

This project combines data analytics, machine learning and business intelligence to develop an experimental delivery intelligence system. The solution follows three analytical approaches:

1. Descriptive Analytics — What happened? Analyse historical orders to understand delivery performance, delay rates, regional differences and monthly trends.
2. Diagnostic Analytics — What factors are associated with delays? Use statistical analysis and exploratory data analysis to investigate relationships between delivery delays and geographical, product-related and operational factors.
3. Predictive Analytics — What might happen? Train machine learning models to estimate the delivery delay risk of individual orders using information available at order approval.

The results are presented through:

- **Power BI:** Historical delivery insights, operational patterns and model performance.
- **Streamlit:** Interactive delivery risk assessment, historical order prediction, batch prediction and what-if analysis.

## Project Objectives

- Build a clean, order-level dataset by integrating multiple relational datasets.
- Explore delivery patterns across locations, product categories and time periods.
- Perform statistical tests to examine relationships between relevant variables.
- Engineer geographical, temporal and historical seller performance features.
- Prevent future data leakage through point-in-time feature engineering.
- Compare machine learning algorithms using appropriate evaluation metrics.
- Evaluate model performance through chronological splits and temporal validation.
- Develop an interactive prediction application with automated feature calculation.
- Verify consistency between notebook and application feature engineering.

## Intended Users and Business Value

The system is designed as an experimental decision-support tool for:

- Logistics managers
- Supply chain analysts
- E-commerce operations teams
- Business analysts

A reliable delivery intelligence system could help these users:

- Identify potentially delayed orders earlier.
- Prioritise orders that require additional monitoring.
- Understand regional and seller-related delivery challenges.
- Support logistics planning and operational decisions.
- Communicate potential delivery risks to customers proactively.

This project demonstrates the delivery intelligence workflow using historical data. Its predictive performance remains limited, and further validation is required before it can support real-world operational decisions.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing, analysis, machine learning and application development |
| SQL | Joining, aggregating and transforming relational data |
| DuckDB | Executing SQL queries directly on datasets |
| Pandas | Data cleaning, manipulation and feature engineering |
| NumPy | Numerical calculations and geographical distance calculations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| SciPy | Statistical hypothesis testing |
| Scikit-learn | Preprocessing, model training and evaluation |
| Joblib | Saving and loading trained machine learning pipelines |
| Jupyter Notebook | Data exploration and machine learning experimentation |
| Power BI | Business intelligence and interactive reporting |
| DAX | Calculated columns, measures and business KPIs |
| Streamlit | Interactive prediction application |
| Git and GitHub | Version control and project documentation |

## Project Workflow
![E-Commerce Delivery Intelligence Workflow](reports/figures/project_workflow.png)

## 4. Dataset

The project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). The dataset contains historical e-commerce transactions from Brazil between 2016 and 2018.

### Original datasets

| Dataset | Records | Description |
|---|---:|---|
| Orders | 99,441 | Order status and delivery timestamps |
| Customers | 99,441 | Customer location information |
| Order Items | 112,650 | Products, sellers, prices and freight costs |
| Products | 32,951 | Product categories and physical dimensions |
| Sellers | 3,095 | Seller location information |
| Payments | 103,886 | Payment information |
| Reviews | 99,224 | Customer review information |
| Geolocation | 1,000,163 | Postal-code geographical coordinates |
| Category Translation | 71 | English product category translations |

All nine datasets were examined during data understanding. The modelling dataset uses selected tables and features relevant to delivery delay prediction. Payment and review information were not included in the final predictive feature set.

### Cleaned dataset

After cleaning and validation:

- Total orders: **96,395**
- On-time orders: **89,862**
- Delayed orders: **6,533**
- Overall delay rate: **6.78%**

Each row represents one valid delivered order.

## 5. Data Understanding

Notebook: [01_data_understanding.ipynb](notebooks/01_data_understanding.ipynb)

Before processing the data, the following checks were performed:

- Dataset dimensions
- Column names and data types
- Missing values
- Missing value percentages
- Duplicate rows
- Primary key uniqueness
- Relationships between datasets

### Why this step was necessary

The original data is distributed across multiple tables with different levels of detail.

For example, one order can contain multiple items. Joining these tables directly without aggregation can create duplicate order records and incorrect business calculations.

Understanding the data structure helps avoid these problems before further analysis.


## 6. Data Cleaning and SQL Transformation

Notebook: [02_data_cleaning.ipynb](notebooks/02_data_cleaning.ipynb)
SQL file: [data_transformation.sql](sql/data_transformation.sql)

DuckDB was used to execute SQL queries on the original datasets.

### SQL techniques used

| Technique | Purpose |
|---|---|
| LEFT JOIN | Combine related datasets while retaining order records |
| GROUP BY | Aggregate multiple order items into a single order |
| COUNT | Calculate the number of items |
| COUNT DISTINCT | Calculate unique products and sellers |
| SUM | Calculate total order value and freight cost |
| AVG | Calculate average product dimensions and weight |
| COALESCE | Handle missing product category translations |
| CTEs | Organise complex transformations into readable steps |
| ROW_NUMBER | Select the most common product category for each order |

### Data cleaning steps

- Retained delivered orders with valid delivery information.
- Converted date columns into datetime format.
- Removed orders with missing essential timestamps.
- Checked the logical sequence of purchase, approval and delivery timestamps.
- Verified that every order ID was unique.
- Assigned an Unknown category where necessary.

### Target variable

The target variable is `is_delayed`. Delivery delay is calculated using the actual and estimated delivery dates.

```text
Delay Days = Actual Delivery Date - Estimated Delivery Date
```

Both dates are normalised to calendar dates.

- `0`: Delivered on or before the estimated date.
- `1`: Delivered after the estimated date.

Actual delivery information is used to create the target and evaluate predictions. It is not included as a direct predictive feature because it is not available when a new order is approved.

## 7. Exploratory Data Analysis

Notebook: [03_exploratory_data_analysis.ipynb](notebooks/03_exploratory_data_analysis.ipynb)

Exploratory Data Analysis (EDA) was performed to understand delivery behaviour before training machine learning models.

### Key business metrics

| Metric | Value |
|---|---:|
| Total analysed orders | 96,395 |
| On-time orders | 89,862 |
| Delayed orders | 6,533 |
| Overall delay rate | 6.78% |
| Average delivery duration | 12.56 days |
| Average delay among delayed orders | 10.62 days |
| Average estimated geographical shipping distance | 600.77 km |

### Delivery status distribution

![Delivery Status](reports/figures/delivery_status.png)

The dataset contains significantly more on-time orders than delayed orders. This creates a class imbalance problem for machine learning.

### Monthly delivery trends

![Monthly Delay Rate](reports/figures/monthly_delay_rate.png)

Monthly analysis helps identify periods with unusually high or low delivery delay rates. Months with very few orders should be interpreted carefully because a small number of delayed orders can produce a disproportionately high delay rate.

### Regional performance

![Regional Performance](reports/figures/regional_performance.png)

Customer state represents the Brazilian state in which the customer is located. Regional analysis helps identify areas where delivery delays occur more frequently.

### Product category analysis

![Category Delay Rate](reports/figures/category_delay_rate.png)

Different product categories may have different delivery patterns due to differences in product dimensions, seller locations, handling requirements and other operational factors. These patterns represent associations and do not establish direct causation.


## 8. Statistical Analysis

A Chi-Square Test of Independence was used to examine the relationship between customer state and delivery status.

### Why the Chi-Square Test was used

Both customer state and delivery status are categorical variables.

The test helps determine whether delivery status is statistically associated with customer state.

### Hypotheses

- Null hypothesis: Customer state and delivery status are independent.
- Alternative hypothesis: Customer state and delivery status are associated.

### Results

| Statistic | Value |
|---|---:|
| Chi-Square statistic | 1784.2572 |
| P-value | Extremely small (reported as 0.0 due to numerical precision) |
| Cramer's V | 0.1361 |
| Minimum expected count | 2.7787 |

The result indicates a statistically significant association between customer state and delivery status.

Cramer's V was calculated because statistical significance alone does not explain the strength of the relationship. The Cramer's V value of 0.1361 indicates a weak association.

Some expected cell counts were below five, so the test results should be interpreted with appropriate caution. Customer state may provide useful predictive information, but it is not sufficient on its own to explain delivery delays.

## 9. Feature Engineering

Feature engineering converts raw information into meaningful inputs that a machine learning model can use.

The project developed two versions of the predictive feature set.

### Version 1: 17 features

#### Order features

- Number of items
- Number of unique products
- Number of sellers
- Total order value
- Total freight cost

These features describe the size and complexity of an order.

#### Product features

- Average product weight
- Average product length
- Average product height
- Average product width

Physical product characteristics may influence transportation and handling requirements.

#### Temporal features

- Order hour
- Day of the week
- Order month
- Weekend indicator
- Estimated delivery days
- Approval duration in hours

Temporal features help the model learn patterns associated with ordering time, promised delivery duration and order processing.

Estimated delivery days are calculated from the approval date to the estimated delivery date.

#### Categorical features

- Customer state
- Product category

These features represent regional and product-related delivery patterns.

### Version 2: 23 features

Notebook: [05_advanced_feature_engineering.ipynb](notebooks/05_advanced_feature_engineering.ipynb)

Six additional geographical and seller performance features were introduced.

| Feature | Purpose |
|---|---|
| avg_shipping_distance_km | Average estimated distance between customer and sellers |
| max_shipping_distance_km | Largest estimated seller-to-customer distance |
| same_state_seller_ratio | Proportion of sellers located in the customer's state |
| avg_seller_delay_rate | Average historical delay rate across sellers |
| max_seller_delay_rate | Highest historical seller delay rate |
| avg_seller_historical_orders | Average number of previously completed seller orders |

### Haversine distance

The Haversine formula was used to estimate geographical distance between seller and customer locations using latitude and longitude.

Postal-code coordinates were calculated using the median latitude and longitude of available geographical records.

This provides an approximate straight-line distance between locations. It does not represent actual road distance or the complete shipping route.

### Why shipping distance was added

Orders travelling longer distances may face different transportation and operational challenges.

Adding distance information allows the model to learn whether geographical separation provides useful predictive information.

### Historical seller performance

Historical seller performance features describe how sellers performed on previously completed orders.

These features were added because a seller's previous delivery behaviour may contain information about future delivery risk.

However, only delivery outcomes already available before the current order's approval time were used.


## Data Leakage Prevention

Data leakage occurs when a model uses information that would not actually be available at the time of prediction.

For example, using the actual delivery date to predict whether an order will be delivered late would give the model access to the answer.

### Prediction point

The prediction point in this project is **order approval time**.

### Historical feature calculation

Seller history was calculated using:

- Cumulative completed order counts.
- Cumulative delayed order counts.
- Historical delivery delay rates.
- Time-based backward matching using `pandas.merge_asof()`.

A seller's historical delivery outcome was included only when that delivery had occurred strictly before the current order's approval time.

```text
Previous delivery date < Current order approval date
```

This is known as point-in-time feature engineering.

The training datasets also excluded orders whose delivery outcomes were not yet available at the beginning of the corresponding validation period.

These steps were designed to reduce future data leakage and make historical predictions more realistic.

## 10. Machine Learning Preprocessing

A Scikit-learn Pipeline and ColumnTransformer were used to manage preprocessing and model training together.

| Technique | Reason |
|---|---|
| Median Imputation | Handle missing numerical features without dropping orders |
| Missing Indicators | Allow Version 2 to retain information about missing numerical values |
| StandardScaler | Bring numerical features to comparable scales |
| Most Frequent Imputation | Handle missing categorical values |
| One-Hot Encoding | Convert categorical values into numerical model inputs |
| Pipeline | Apply the same preprocessing during training and prediction |

Preprocessing was fitted using the corresponding training data rather than the complete dataset.

Saving preprocessing and the model together also helps maintain consistency between notebooks and the Streamlit application.


## Machine Learning Experiments

The project contains three major experiments.

These experiments were performed to understand model performance, compare feature sets, and investigate how predictions behave across different time periods.

### Experiment 1: Initial machine learning model

Notebook: [04_machine_learning.ipynb](notebooks/04_machine_learning.ipynb)

Version 1 used 17 predictive features.

The following models were evaluated:

| Model | Purpose |
|---|---|
| Dummy Classifier | Establish a simple performance benchmark |
| Logistic Regression | Estimate the probability of delivery delays |
| Decision Tree | Learn non-linear decision rules |
| Random Forest | Combine multiple decision trees |

#### Why use a Dummy Classifier?

Most orders in the dataset are delivered on time.

A model that always predicts on-time delivery can achieve high accuracy without identifying any delayed orders.

The Dummy Classifier provides a baseline against which actual machine learning models can be compared.

#### Initial temporal split

The data was sorted by order approval time and divided using approximately 70%, 85% and 100% chronological boundaries.

- Training: Earlier orders before the 70% boundary.
- Validation: Orders between the 70% and 85% boundaries.
- Testing: Latest orders after the 85% boundary.

Additional delivery-outcome availability rules were applied to training and validation.

Therefore, the final training and validation sizes are not exactly 70% and 15% of the dataset.

#### Validation results

| Model | ROC AUC | Average Precision |
|---|---:|---:|
| Logistic Regression | 0.7382 | 0.1061 |
| Random Forest | 0.6921 | 0.0972 |
| Decision Tree | 0.6065 | 0.0770 |
| Dummy Classifier | 0.5000 | 0.0429 |

Logistic Regression achieved the highest Average Precision in this experiment.

The models struggled to identify delayed orders using the default classification threshold of 0.50.

A lower threshold was selected using the validation set and F2-score, which gives greater importance to recall.

The selected Version 1 threshold was **0.08**.


### Experiment 2: Advanced features and temporal validation

Notebook: [06_improved_model.ipynb](notebooks/06_improved_model.ipynb)

Version 2 used 23 features, including geographical distance and historical seller performance.

Instead of relying on a single validation period, two expanding chronological validation folds were used.

#### Temporal validation structure

```text
Fold 1:
|---- Training (first 55%) ----| Validation (55%-70%) |

Fold 2:
|-------- Training (first 70%) --------| Validation (70%-85%) |

Final Test:
|---------------- Earlier Data ----------------| Latest 15% |
```

Training windows expand over time.

Each validation fold contains orders approved later than the orders used for training.

Only training and validation outcomes available before their respective cutoffs were included in this experiment.

#### Why use temporal validation?

E-commerce operations change over time.

A random split can mix earlier and later orders, making it difficult to understand how a model will perform on future transactions.

Temporal validation helps evaluate whether patterns learned from earlier orders remain useful in later periods.

#### Two-fold mean validation results

| Model | Mean ROC AUC | Mean Average Precision |
|---|---:|---:|
| Logistic Regression | 0.7006 | 0.1675 |
| Random Forest | 0.6587 | 0.1372 |
| Gradient Boosting | 0.6549 | 0.1289 |
| Dummy Classifier | 0.5000 | 0.0828 |

Logistic Regression again achieved the highest mean Average Precision.

The final Version 2 decision threshold of **0.12** was selected by maximising F1-score on the validation set.

However, Version 2 did not outperform Version 1 on several metrics in the latest test period.

This motivated a more consistent comparison of the two feature sets.


### Experiment 3: Consistent temporal comparison

The earlier experiments used different validation designs.

To compare the effect of the additional features more fairly, both versions of Logistic Regression were evaluated again using:

- The same chronological boundaries.
- The same training orders.
- The same validation orders.
- The same evaluation metrics.

Training outcomes were still required to be available before the corresponding validation period.

However, validation assessment was performed retrospectively using all orders approved within each validation window, including orders whose final delivery outcomes became available after the window ended.

This reduces the risk of excluding slower deliveries simply because they were not completed before an arbitrary validation cutoff.

#### Final retrospective validation comparison

| Feature Set | Mean ROC AUC | Mean Average Precision | Mean AP Lift |
|---|---:|---:|---:|
| Version 1 | 0.6998 | 0.1936 | 2.131 |
| Version 2 | 0.7151 | 0.2076 | 2.274 |

Version 2 performed better across both matched historical validation folds.

This suggests that the additional features provided useful predictive information in those historical periods.

However, this does not establish that Version 2 will consistently outperform Version 1 on future orders.

Detailed results:

- [Temporal Validation Results](reports/metrics/temporal_validation.csv)
- [Temporal Audit Results](reports/metrics/temporal_audit.csv)
- [Final Feature Set Comparison](reports/metrics/final_model_comparison.csv)


## 11. Model Evaluation

Accuracy was not used as the primary model selection metric because the dataset is highly imbalanced.

### Evaluation metrics

| Metric | Meaning |
|---|---|
| Accuracy | Proportion of all predictions that are correct |
| Precision | Proportion of flagged orders that are actually delayed |
| Recall | Proportion of actual delayed orders successfully identified |
| F1-score | Balance between precision and recall |
| F2-score | Gives recall greater importance than precision |
| ROC AUC | Ability to rank delayed orders above on-time orders |
| Average Precision | Summarises precision-recall performance across thresholds |
| AP Lift | Average Precision relative to the positive-class prevalence |
| Brier Score | Measures the squared error of predicted probabilities |

### Latest chronological test results

Both model versions were evaluated on the latest 14,460 historical orders.

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| Model | Logistic Regression | Logistic Regression |
| Input features | 17 | 23 |
| Decision threshold | 0.08 | 0.12 |
| Accuracy | 59.14% | 68.95% |
| Precision | 6.57% | 6.38% |
| Recall | 64.62% | 45.72% |
| F1-score | 0.1192 | 0.1119 |
| ROC AUC | 0.6491 | 0.6383 |
| Average Precision | 0.0778 | 0.0707 |
| Brier Score | 0.0436 | 0.0487 |

Version 2 achieved higher accuracy but lower precision, recall, ROC AUC and Average Precision in the latest test period.

The two models also used different threshold selection objectives, which affects their classification results.

### Why Version 2 was selected

Version 2 was selected for the experimental Streamlit implementation because it achieved better results in the matched retrospective temporal comparison and supported more detailed operational features.

It also allows geographical and seller performance information to be generated automatically during prediction.

Version 2 should not be interpreted as conclusively superior to Version 1.

The latest test results show that the model's performance is not stable across all time periods.

### Understanding temporal drift

Temporal drift refers to changes in the characteristics of data over time.

Delivery delays may become more or less frequent as order volumes, seller behaviour, regional demand and logistics conditions change.

The variation in model performance and delay prevalence across historical periods suggests that temporal stability requires further investigation.

![Temporal Stability](reports/figures/temporal_stability.png)


## Confusion Matrix

The Version 2 model was evaluated at a decision threshold of 0.12.

| Actual Status | Predicted Delayed | Predicted On-Time |
|---|---:|---:|
| Delayed | 283 | 336 |
| On-Time | 4,154 | 9,687 |

### Interpretation

- **True Positives:** 283 delayed orders were correctly identified.
- **True Negatives:** 9,687 on-time orders were correctly identified.
- **False Positives:** 4,154 on-time orders were incorrectly flagged.
- **False Negatives:** 336 delayed orders were missed.

The model identified 45.72% of actual delayed orders.

However, precision was only 6.38%, meaning that most flagged orders were not actually delayed.

Although the model provides some ability to rank delivery risk above the baseline, its high false-positive rate limits its usefulness for real operational decisions.

Further improvements and independent validation are required.


## 12. Feature Importance

Permutation Importance was used to understand which input features contributed to the Version 2 model's predictions.

### How Permutation Importance works

The values of one feature are shuffled while the other features remain unchanged.

The resulting decrease in model performance indicates how much the model relied on that feature.

Average Precision was used as the scoring metric.

### Most important features

| Feature | Importance |
|---|---:|
| Estimated delivery days | 0.04081 |
| Same-state seller ratio | 0.02308 |
| Customer state | 0.02288 |
| Average shipping distance | 0.01082 |
| Maximum historical seller delay rate | 0.00896 |

![Feature Importance](reports/figures/feature_importance_v2.png)

Estimated delivery days had the highest measured importance.

The geographical features also provided useful information, although their contribution varied.

Not every additional feature improved performance. Some features had small or negative measured importance.

Permutation Importance describes model behaviour. It does not establish that a feature directly causes delivery delays.


## 13. Power BI Business Intelligence Report

[View the Power BI Report (PDF)](dashboard/delivery_intelligence.pdf)

A three-page Power BI report was developed to present business insights and historical model performance. DAX measures, calculated columns, slicers and interactive charts were used.

### Page 1: Executive Overview

Provides a general summary of delivery operations.

Includes:

- Total orders
- On-time orders
- Delayed orders
- Delay rate
- Average delivery duration
- Average delay duration
- Monthly delivery trends
- Regional delay rates
- Delivery status distribution

### Page 2: Delivery Delay Analysis

Explores shipping and operational patterns.

Includes:

- Average estimated shipping distance
- Same-state delivery delay rate
- Interstate delivery delay rate
- Delay rate across distance bands
- Delay rate by shipping route type
- Delay rate by product category

For the complete analysed dataset, the report showed:

| Route Type | Delay Rate |
|---|---:|
| Same-State | 4.52% |
| Interstate | 8.03% |

This indicates an association between route type and delivery delays.

### Page 3: Predictive Intelligence

Explains machine learning performance on the historical test set.

Includes:

- Scored orders
- Flagged orders
- Actual delayed orders
- Model precision
- Model recall
- Model accuracy
- Confusion matrix
- Prediction outcome distribution
- Monthly predicted versus actual delay rates

The prediction page is restricted to historical orders for which model predictions are available.

A PDF version is provided so that the report can be viewed without installing Power BI. The PDF is a static export of the interactive report.


## 14. Streamlit Prediction Application

[Launch Delivery Risk Intelligence](https://olist-delivery-intelligence.streamlit.app/)

The trained Version 2 model was integrated into a Streamlit application.

The application loads the saved preprocessing pipeline, model and decision threshold.

It provides four prediction modes.

### New Order Assessment

Allows users to enter basic order information, including:

- Product ID
- Seller ID
- Customer postal-code prefix
- Customer state
- Quantity
- Order value
- Freight cost
- Relevant order dates and times

The application automatically retrieves product information and seller records.

It calculates geographical distance, historical seller performance and temporal features.

The current interface supports one product and one seller per new order, with multiple quantities of the same product allowed.

### Historical Order Assessment

Users can select an existing historical test order using its order ID.

The application retrieves its previously prepared features and generates a delivery risk assessment.

### Batch Prediction

Allows users to upload a CSV containing historical order IDs.

The application retrieves matching order features, generates predictions, and sorts orders according to their estimated delay risk.

Prediction results can be downloaded as a CSV file.

### Advanced What-if Analysis

Allows users to manually modify predictive features and explore how the model's estimated risk changes under different scenarios.

These changes represent model sensitivity, not proof that modifying a feature will cause a particular real-world outcome.

### Prediction output

The application displays:

- Estimated delivery risk
- Decision threshold
- Predicted delivery status
- Automatically generated features
- Relevant warning or monitoring guidance

The application also provides a download option for the Power BI report.

### Prediction logic

```text
If estimated delay risk >= 0.12:
    Flagged as potentially delayed

Otherwise:
    Predicted on-time delivery
```

The risk score is a model estimate, not a guaranteed delivery outcome.

## 15. Feature Engineering Consistency Testing

Script: [test_feature_engineering.py](app/test_feature_engineering.py)

A consistency test was created to verify that the Streamlit feature engineering implementation produces the same inputs as the notebook-based feature engineering pipeline.

### Why this testing was necessary

A trained model expects inputs in the same format and meaning as the features used during training. Differences between notebook preprocessing and application preprocessing can produce incorrect predictions.

### Test methodology

- Selected 50 historical single-item test orders.
- Reconstructed all 23 features using the application feature engineering function.
- Compared the reconstructed values with the previously engineered notebook features.
- Generated predictions using both sets of inputs.
- Compared the resulting risk scores.

### Results

| Test | Result |
|---|---:|
| Historical orders tested | 50 |
| Features compared per order | 23 |
| Total feature comparisons | 1,150 |
| Feature match rate | 100% |
| Prediction score match rate | 100% |
| Maximum probability difference | 0.0 |

These results confirm feature and prediction consistency for the tested sample.

They do not mean that the model predicts delivery delays with 100% accuracy.

## 16. Application Architecture

![Delivery Risk Intelligence Architecture](reports/figures/application_architecture.png)

The deployed application uses compact reference tables derived from the original Olist dataset.

This avoids requiring the complete raw dataset every time the application starts.


## Repository Structure

```text
Ecommerce_Delivery_Intelligence/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── feature_engineering.py
│   ├── prepare_demo_data.py
│   ├── prepare_deployment_data.py
│   ├── streamlit_app.py
│   ├── test_feature_engineering.py
│   └── requirements.txt
│
├── dashboard/
│   ├── delivery_intelligence.pbix
│   └── delivery_intelligence.pdf
│
├── data/
│   ├── deployment/
│   │   ├── customer_states.csv
│   │   ├── geo_lookup.csv
│   │   ├── products.csv
│   │   ├── seller_history.csv
│   │   └── sellers.csv
│   │
│   └── processed/
│       └── inference_demo_orders.csv
│
├── models/
│   ├── delivery_delay_model_v2.joblib
│   ├── model_metadata.json
│   └── model_metadata_v2.json
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_machine_learning.ipynb
│   ├── 05_advanced_feature_engineering.ipynb
│   └── 06_improved_model.ipynb
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── sql/
│   └── data_transformation.sql
│
├── .gitignore
├── DATA_LICENSE.md
├── LICENSE
├── README.md
└── requirements.txt
```

The original raw dataset and larger intermediate processing files are excluded from the repository.


## 17. Installation and Execution

The project was developed using Python 3.12.

### Clone the repository

```bash
git clone https://github.com/meenaljo2006/Ecommerce_Delivery_Intelligence.git

cd Ecommerce_Delivery_Intelligence
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### Run the prediction application

Install the application dependencies:

```bash
python -m pip install -r app/requirements.txt
```

Launch Streamlit:

```bash
streamlit run app/streamlit_app.py
```

The repository includes the experimental model, reference tables and historical inference dataset required for the application.

### Reproduce the data science workflow

To reproduce the notebook-based experiments:

1. Download the original Olist dataset from Kaggle.
2. Create a `data/raw/` directory.
3. Extract the nine original CSV files into that directory.
4. Install the notebook and analysis dependencies.

```bash
python -m pip install -r requirements.txt
```

5. Execute notebooks 01 to 06 in numerical order, using the notebooks directory as their working directory.

The notebooks regenerate the intermediate processed datasets and machine learning artifacts.

The root requirements file represents the original Windows development environment. Platform-specific dependencies may require adjustment on other operating systems.

### Regenerate application datasets

After completing the notebooks:

```bash
python app/prepare_demo_data.py
python app/prepare_deployment_data.py
```

### Run consistency tests

```bash
python app/test_feature_engineering.py
```

This test requires the original raw datasets and regenerated intermediate datasets.

## 18. Project Limitations

- The dataset contains historical transactions from 2016 to 2018 and does not represent current logistics conditions.
- Only valid delivered orders were included in the main modelling dataset.
- The dataset is highly imbalanced, with delayed orders representing only 6.78% of analysed orders.
- The model has low precision and produces a high number of false alerts.
- Version 2 performs better in matched historical validation but is weaker than Version 1 on several latest-period test metrics.
- The latest test results were examined during model comparison. A separate, untouched evaluation period is needed to confirm final performance independently.
- Geographical distance is an approximation rather than actual transportation distance.
- Real-world conditions such as weather, traffic, carrier capacity and warehouse operations are not included.
- The new-order application currently supports a single product and seller per order.
- Feature consistency testing was conducted on a limited sample of 50 historical single-item orders.
- Prediction scores have not been validated or calibrated for present-day logistics operations.

The application is intended for educational exploration and experimental risk assessment.

## 19. Future Improvements

- Collect more recent e-commerce data.
- Investigate temporal drift and changing delivery patterns.
- Evaluate additional class imbalance handling techniques.
- Improve prediction precision and probability calibration.
- Select classification thresholds based on realistic operational costs.
- Add carrier, warehouse, traffic and weather-related features.
- Evaluate the model on a completely independent future dataset.
- Support multiple products and sellers in new-order predictions.
- Develop automated model monitoring and retraining workflows.

## Dataset and License

This project uses the Brazilian E-Commerce Public Dataset by Olist, licensed under CC BY-NC-SA 4.0. For more information, see [DATA_LICENSE.md](DATA_LICENSE.md). Project source code is available under the [MIT License](LICENSE).