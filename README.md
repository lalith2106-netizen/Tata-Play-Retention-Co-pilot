# Tata Play Retention Co-pilot

An AI/ML-based customer retention project that analyzes subscriber data, predicts churn risk, classifies customer support tickets, retrieves company policies, and generates personalized retention recommendations.

## Overview

Customer churn is a major challenge for subscription-based businesses. This project combines machine learning, data analysis, ticket processing, and policy retrieval to identify subscribers who may leave a service and recommend suitable retention actions.

The project covers:

- Data cleaning and database preparation.
- Churn prediction using Logistic Regression.
- Customer segmentation using K-Means clustering.
- Revenue-at-risk analysis.
- Support ticket classification using different prompting strategies.
- Structured ticket information extraction with Pydantic.
- Policy retrieval using ChromaDB.
- Automated retention brief generation.

### Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SQLite
- Pydantic
- ChromaDB
- Joblib
- VS Code

### Project Structure

```text
Tata-Play-Retention-Co-pilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
│
├── outputs/
│   ├── tata_play.db
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── part_a_data.py
│   ├── part_b_churn.py
│   ├── part_c_segmentation.py
│   ├── part_d_copilot.py
│   ├── llm_client.py
│   └── copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce

### Requirements

- Python 3.12 or compatible Python version.
- VS Code or another Python editor.
- Git.
- Required Python packages listed in `requirements.txt`.

### Setup

1. Open the project folder in VS Code.
2. Open the terminal in the project root directory.
3. Create a virtual environment:

```powershell
python -m venv .venv
```

4. Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

5. Install the dependencies:

```powershell
pip install -r requirements.txt
```

### Run the Project

Run the project stages in order so that the required datasets, database, and saved model are generated before Part D.

```powershell
python generate_data.py
python src/part_a_data.py
python src/part_b_churn.py
python src/part_c_segmentation.py
python src/part_d_copilot.py
```

The Part D workflow uses the supplied mock LLM by default. It does not require a live API key for the mock tests.

## Part A — Data Foundation: Audit, Clean, Store, Query

### 1. Data Audit

Part A focuses on auditing, cleaning and storing subscriber, recharge and plan datasets. The raw data was inspected using Pandas before applying any cleaning operations.

**Subscribers dataset**

| Audit item | Result |
|---|---:|
| Original shape | 2,415 × 17 |
| Exact duplicate rows | 15 |
| Distinct subscriber IDs | 2,400 |
| Missing age | 99 (4.10%) |
| Missing payment mode | 116 (4.80%) |
| Missing next-cycle recharge | 516 (21.37%) |
| Invalid ages outside 10–100 | 6 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |

**Recharges dataset**

| Audit item | Result |
|---|---:|
| Original shape | 13,055 × 6 |
| Exact duplicate rows | 60 |
| Distinct recharge IDs | 12,995 |
| Invalid amount formats | 366 |
| Distinct raw status spellings | 6 |
| Recharge rows with unknown subscriber IDs | 10 |

**Plans dataset**

| Audit item | Result |
|---|---:|
| Original records | 6 |
| Exact duplicate rows | 0 |

The data types, missing-value counts and missing-value percentages of every column were inspected for the raw subscriber and recharge tables.

### 2. Data Cleaning

The following cleaning operations were performed using Pandas:

**Subscribers**
- Removed 15 exact duplicate rows, leaving 2,400 subscribers.
- Standardized city names by trimming spaces, ignoring case and mapping alternative spellings to seven standard cities.
- Standardized `auto_renew` values into `Yes` and `No`.
- Converted 6 invalid ages outside the 10–100 range into missing values.
- Preserved existing missing values instead of filling them.

**Recharges**
- Removed 60 exact duplicate rows.
- Removed 10 recharge records belonging to unknown subscribers.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid recharge amounts using the corresponding subscriber's `monthly_recharge_inr`.
- Converted recharge statuses into lowercase.
- Parsed recharge dates into datetime values.

**Plans**
- Copied the plans dataset without modification.

Missing values were not filled during Part A because imputation must happen inside the Part B preprocessing pipeline after splitting the data. This prevents information from validation or test rows from influencing the training process.

### 3. Cleaned Dataset Results

The cleaned datasets were saved as CSV files in `data/clean/`.

| Dataset | Final records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

**City distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution**

| Value | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

**Remaining missing values**

| Column | Missing values |
|---|---:|
| Age | 104 |
| Payment mode | 114 |

**Recharge status distribution**

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge amount: **INR 6,457,573**.

The cleaned subscriber dataset contains 514 churned subscribers, representing 21.42% of the total.

### 4. Database Design

The three cleaned datasets were stored in an SQLite database using Python's `sqlite3` library and Pandas `DataFrame.to_sql()` method.

Database location: `data/tataplay.db`

The database contains three tables:
- `subscribers`
- `recharges`
- `plans`

The database was validated to confirm the following row counts:

| Table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

### 5. SQL Analysis

Four SQL queries were written in `sql/queries.sql` and executed against the SQLite database. Only successful recharges were considered for revenue and spending calculations.

**Q1. Successful Recharge Revenue by Plan**

Used `INNER JOIN` to combine plans, subscribers and successful recharges. Calculated total revenue, average recharge amount and distinct subscribers.

| Plan | Revenue (INR) | Average (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium plan has the highest successful recharge revenue.

The Premium plan's revenue was also independently confirmed using a Pandas `groupby` calculation.

**Q2. Subscribers Without Successful Recharges**

Used `LEFT JOIN` to identify subscribers who never completed a successful recharge.

Results:
- Subscribers without successful recharges: **76**
- Subscribers with zero tenure: **68**

An `INNER JOIN` would return only subscribers who have matching successful recharge records. Therefore, it would exclude the 76 subscribers without successful recharges from the result.

**Q3. City-wise Subscriber Spending Ranking**

Used three SQL window functions:
- `RANK()`: assigns the same rank to tied values and skips the next rank.
- `DENSE_RANK()`: assigns the same rank to tied values without skipping ranks.
- `ROW_NUMBER()`: assigns a unique row number, using subscriber ID to break ties.

Subscribers with `RANK() = 1` per city:

| City | Subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

**Kolkata's first four rows**

| Subscriber ID | Total spend (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For finding all top spenders per city, `RANK()` is appropriate because it includes ties; `DENSE_RANK()` also includes ties but numbers subsequent ranks differently, while `ROW_NUMBER()` keeps only one subscriber at rank 1.

**Q4. Running Recharge Total**

Used `SUM(amount_inr) OVER()` to calculate the running total of successful recharges for subscriber `TP00010`, ordered by recharge date and recharge ID.

Results:
- Successful recharges: 5
- Amount per recharge: INR 498
- Final running total: **INR 2,490**

### 6. Outcome

Part A established a cleaned and structured data foundation for the remaining project tasks, including churn prediction, customer segmentation, policy retrieval and retention recommendations.

The clean CSV files and SQLite database are used by Parts B, C and D.

## Part B — Churn Prediction You Can Trust

### 1. Problem Framing

The objective is to predict which Tata Play subscribers are likely to churn in April 2026. The prediction helps the retention desk identify customers who may leave and take action before cancellation.

| Framing question | Answer |
|---|---|
| What decision does the prediction drive? | Whether a subscriber should receive a retention offer. |
| Who acts on the prediction? | The retention desk contacts high-risk subscribers and provides suitable offers. |
| What is the exact target column? | `churned` |
| What type of target is it? | Categorical binary target: 0 = stays, 1 = churns. |
| What does a wrong prediction cost? | Missing a churner costs ₹1,200. Giving an unnecessary offer costs ₹300. |

**Class balance:**

- Total subscribers: 2,400
- Subscribers who stayed: 1,886
- Subscribers who churned: 514
- Churn rate: 21.42%

### 2. Data Preparation and Feature Engineering

Part B uses the cleaned subscriber and recharge datasets from Part A.

Recharge features were calculated using data up to 31 March 2026.

Three features were created:

- `n_success_6m`: Number of successful recharges during the previous six months.
- `n_failed_6m`: Number of failed recharges during the previous six months.
- `recency_days`: Days between 31 March 2026 and the last successful recharge.

Subscribers without recharge history receive zero for both recharge counts. Recency is missing for 76 subscribers because they have no successful recharge in the period.

**Features used for modelling**

The model uses 12 numerical features:

`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.

The four categorical features are:

`city`, `plan_id`, `payment_mode`, `auto_renew`.

**Data leakage prevention**

The following columns were excluded from normal model features because they would not be available at prediction time:

- `closure_request_logged`
- `next_cycle_recharge_inr`

The leakage experiment compared a Random Forest with and without these columns.

| Experiment | Validation Accuracy | Validation F1 |
|---|---:|---:|
| With leakage columns | 0.9833 | 0.9612 |
| Without leakage columns | 0.8229 | 0.5143 |

The leaky model achieves an artificially high score because it uses information that would not be available when making a real prediction. Therefore, its performance cannot be trusted for future subscribers, and those columns must not be used in the production model.

**Train, validation and test split**

The data was divided using stratified train-test splitting with `random_state=42`.

| Dataset | Total rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

- Training data is used to fit preprocessing and machine learning models.
- Validation data is used to compare models and select the business-cost threshold.
- Test data is used only for the final evaluation after model and threshold selection.

### 3. Preprocessing Without Data Leakage

A `ColumnTransformer` was created for preprocessing.

**Numerical features:**
- Missing values are filled using `SimpleImputer(strategy="median")`.
- `StandardScaler` is used to scale the numerical values.

**Categorical features:**
- Missing values are filled using `SimpleImputer(strategy="most_frequent")`.
- `OneHotEncoder(handle_unknown="ignore")` converts categories into numerical features.

The preprocessing pipeline was fitted only on training data.

**Preprocessing results**

| Diagnostic | Result |
|---|---:|
| Transformed feature count | 31 |
| Learned age median | 38.0 |
| Scaler training tenure mean | 22.6528 |
| Full-data tenure mean | 22.46 |
| Missing values after transformation | 0 |

The two tenure means differ because the scaler was fitted only on the training dataset, while the full-data mean includes training, validation and test rows.

Every machine learning model uses a pipeline containing this preprocessing transformer.

### 4. Baseline Models and Overfitting

**Majority-class baseline**

The majority baseline always predicts that the subscriber will stay.

| Metric | Result |
|---|---:|
| Accuracy | 0.7854 |
| Churn-class F1 | 0.0000 |

**Logistic Regression baseline**

`LogisticRegression(max_iter=1000)` was trained using the preprocessing pipeline.

| Metric | Result |
|---|---:|
| Accuracy | 0.8333 |
| Precision | 0.6456 |
| Recall | 0.4951 |
| F1 | 0.5604 |

**Decision Tree depth experiment**

The decision tree was tested with maximum depths from 1 to 10.

| Max Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9438 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

Depth 6 produced the best validation F1 score of approximately 0.545.

**Overfitting comparison**

| Model | Training Accuracy | Validation F1 |
|---|---:|---:|
| Unrestricted Decision Tree | 1.0000 | 0.4595 |
| Default Random Forest | 1.0000 | 0.5143 |

The widening difference between training performance and validation performance indicates overfitting. A greedy decision tree repeatedly selects splits that improve training performance, but deeper splits can capture noise instead of patterns that generalize to new subscribers.

### 5. Hyperparameter Tuning with Cross-Validation

Five-fold stratified cross-validation was used:

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`

Both model searches used `GridSearchCV` with `scoring="f1"` and training data only.

**Logistic Regression grid**

Values tested for C:

`{0.01, 0.1, 1, 10, 100}`

- Combinations: 5
- Total model fits: 25
- Best parameter: `C=100`
- Mean CV F1: 0.5073
- CV standard deviation: 0.0352

**Random Forest grid**

| Parameter | Values |
|---|---|
| `n_estimators` | 50, 100, 150 |
| `max_depth` | 3, 4, 5, 6, 8 |
| `max_features` | 3, 4, 5 |

- Total combinations: 3 × 5 × 3 = 45
- Total model fits: 45 × 5 = 225
- Best parameters: `n_estimators=100`, `max_depth=8`, `max_features=5`
- Mean CV F1: 0.4385
- CV standard deviation: 0.0614

Logistic Regression has a smaller standard deviation, so its performance is more consistent across folds. This matters because consistent performance suggests less variation when the model is trained on different samples of the data.

### 6. Cost-Based Threshold Selection and Test Evaluation

The default classification threshold of 0.5 was not used automatically.

For each tuned model, churn probabilities were calculated on the validation dataset. Thresholds from 0.10 to 0.90 were tested in steps of 0.05.

The business cost formula is:

`Total Cost = (Missed Churners × ₹1,200) + (Unnecessary Offers × ₹300)`

**Selected validation thresholds**

| Model | Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

Random Forest was selected because it achieved the lower validation business cost.

**Final test results for both models**

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.4574 | 0.8350 | 0.5911 | ₹51,000 |
| Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.5248 | 0.7184 | 0.6066 | ₹54,900 |

**Comparison with reference policies**

The test set contains 103 actual churners.

| Policy | Test Business Cost |
|---|---:|
| No action | ₹123,600 |
| Offer everybody | ₹113,100 |
| Selected Random Forest | ₹54,900 |

**Selected model: Random Forest**

Random Forest was selected using its lower validation cost of ₹53,100 rather than its test result. Its test cost is ₹54,900, which is approximately 44.4% of the no-action cost. It achieves 0.7184 recall and 0.6066 F1, passing both required performance thresholds. Although Logistic Regression is more consistent across cross-validation folds and easier to explain, Random Forest provides the lower validation business cost and a better test F1 score. Its feature importances also provide useful information about the factors associated with churn.

**Final Random Forest test metrics**

| Metric | Result |
|---|---:|
| Accuracy | 0.8000 |
| Precision | 0.5248 |
| Recall | 0.7184 |
| F1 Score | 0.6066 |
| ROC-AUC | 0.8656 |
| Business Cost | ₹54,900 |

The selected model satisfies all acceptance criteria:

- Test cost is below ₹74,160.
- Recall is above 0.55.
- F1 score is above 0.50.

### 7. Feature Importance and Model Persistence

**Top five Random Forest features**

| Feature | Importance |
|---|---:|
| `numeric__support_calls_90d` | 0.196122 |
| `numeric__recency_days` | 0.090646 |
| `numeric__tenure_months` | 0.081846 |
| `numeric__n_success_6m` | 0.078591 |
| `numeric__hd_hours_per_week` | 0.066802 |

Support calls are the most important feature, indicating that customer support activity provides useful information for identifying subscribers at risk of leaving. Recharge recency and tenure are also important signals.

**Logistic Regression coefficient interpretation**

| Feature | Coefficient | Business interpretation |
|---|---:|---|
| `support_calls_90d` | +1.0747 | More support calls are associated with higher churn probability. |
| `tenure_months` | -0.5112 | Longer subscriber tenure is associated with lower churn probability. |
| `n_failed_6m` | +0.2111 | More failed recharges are associated with higher churn probability. |

These coefficient signs describe associations learned by the model, not proof of cause and effect.

**Model persistence**

The selected Random Forest pipeline was saved using `joblib.dump` to:

`outputs/churn_model.joblib`

It was then reloaded using `joblib.load`.

The original and reloaded models produced identical test probabilities and class predictions.

**Test scores**

The file `outputs/test_scores.csv` contains 480 test subscribers with these columns:

- `subscriber_id`
- `churn_probability`
- `churned`

**Preprocessing and evaluation order**

1. Split the complete dataset into training, validation and test sets.
2. Fit preprocessing and tune models using training rows only.
3. Compare models and select thresholds using validation rows.
4. Evaluate the selected models once on the test rows.
5. Save the selected model and test predictions.

No imputer, scaler, encoder or threshold search was fitted or selected using test rows.

### Saved Outputs

The following files are saved in the `outputs/` directory:

- `churn_model.joblib` — selected Random Forest pipeline.
- `churn_threshold.json` — selected decision threshold.
- `test_scores.csv` — test subscriber IDs, churn probabilities and actual churn labels.
- `test_model_comparison.csv` — test comparison of both models.
- `validation_cost_results.csv` — validation threshold and cost results.
- `forest_feature_importance.csv` — Random Forest feature importance.
- `logistic_coefficients.csv` — Logistic Regression coefficients.
- `logistic_cv_results.csv` — Logistic Regression tuning results.
- `forest_cv_results.csv` — Random Forest tuning results.

**Conclusion**

Part B successfully builds and evaluates a churn prediction model using historical subscriber and recharge information. The selected Random Forest model meets the required test performance and business-cost criteria. Its predictions can be used by the retention desk to prioritize subscribers for suitable retention actions.

## Part C — Customer Segmentation, Spend Prediction and Revenue at Risk

### 1. Customer Segmentation Using K-Means

Applied K-means clustering to group subscribers based on three standardized features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

Evaluated K values from 2 to 8 using inertia and silhouette scores, with `n_init=10` and `random_state=42`.

**K-means evaluation results:**

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

Selected **K = 3** based on the elbow pattern, silhouette results and business interpretation.

Inertia decreases as the number of clusters increases because more clusters fit the data more closely. Although K=2 has the highest silhouette score, K=3 provides three meaningful business groups that are easier to use for customer retention strategies.

**Segment profiles:**

| Segment | Subscribers | Average Tenure | Average Viewing Hours | Average Recharge | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Premium | 651 | 34.187 | 31.729 | ₹872.60 | 11.1% |
| Regular | 717 | 32.416 | 13.362 | ₹404.24 | 16.0% |
| At-Risk | 1,032 | 8.145 | 13.397 | ₹464.75 | 31.7% |

**Recommended business actions:**

- **Premium:** Offer loyalty benefits and premium add-ons.
- **Regular:** Maintain engagement through regular communication.
- **At-Risk:** Prioritize retention calls and suitable offers.

**New subscriber prediction:**

Tested a new subscriber with the following details:

- Tenure: 4 months
- Viewing hours: 15 per week
- Monthly recharge: ₹520

Calculated Euclidean distances from the new subscriber to all three cluster centroids.

| Segment | Euclidean Distance |
|---|---:|
| Premium (Segment 0) | 2.8803 |
| Regular (Segment 1) | 1.9155 |
| At-Risk (Segment 2) | 0.3766 |

The At-Risk segment has the smallest distance. Therefore, the new subscriber was assigned to **Segment 2 — At-Risk**.

The manual distance calculation matched the result returned by `KMeans.predict()`.

**Note:** Cluster numbers are labels only. They do not represent any ranking or order.

### 2. Correlation Analysis

Calculated the correlation matrix for the following four features:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

Identified five feature pairs with an absolute correlation greater than 0.90.

| Feature Pair | Correlation |
|---|---:|
| Hours watched – HD hours | 0.979 |
| Hours watched – Sports hours | 0.947 |
| Hours watched – Channels watched | 0.938 |
| HD hours – Sports hours | 0.927 |
| HD hours – Channels watched | 0.921 |

The strongest correlation was between total viewing hours and HD viewing hours (0.979). These highly correlated features may contain overlapping information.

### 3. Next-Cycle Spend Prediction

Built a regression model to predict the next-cycle recharge amount using only non-churned subscribers.

Used exactly seven input features:

1. `monthly_recharge_inr`
2. `tenure_months`
3. `hours_watched_per_week`
4. `hd_hours_per_week`
5. `sports_hours_per_week`
6. `channels_watched`
7. `support_calls_90d`

Split the data into training and testing sets using an 80:20 ratio with `random_state=42`.

- Training rows: 1,508
- Testing rows: 378

Compared three models using StandardScaler pipelines:

- Linear Regression
- Ridge Regression
- Lasso Regression

Used five-fold GridSearchCV to select the best alpha values for Ridge and Lasso from the specified alpha grid.

**Regression comparison:**

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | Not applicable | 0.994115 | 0.992995 | 20.156735 | 24.701481 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156357 | 24.701032 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.113494 | 24.648755 |

Lasso achieved the highest test R² of 0.993025 and the lowest MAE and RMSE among the three models.

**Lasso feature selection:**

Lasso reduced the coefficients of three features to zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

This shows that Lasso can reduce the influence of less useful or redundant features while keeping the remaining important features.

### 4. Model Stability

Compared coefficient stability using five different 80% training samples.

Calculated the population standard deviation of the model coefficients.

| Model | Population Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge | 0.8955 |

Ridge showed lower coefficient variation than Linear Regression. This indicates that Ridge produced more stable coefficients across different training samples.

### 5. Revenue at Risk and Retention Prioritization

Used the selected Ridge model to predict next-cycle recharge amounts for the 480 subscribers in the Part B test set.

Combined predicted recharge amounts with churn probabilities to calculate revenue at risk.

**Formula:**

Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge

Ranked subscribers based on their estimated revenue at risk and identified the top 15 subscribers for retention prioritization.

**Results:**

- Top subscribers identified: 15
- Total estimated revenue at risk: **₹8,716.53**
- Subscribers who actually churned among the top 15: **12**
- Churned proportion among the top 15: **80%**

**Evaluation note:** These 480 subscribers belong to a test set whose actual churn outcomes are already known. Therefore, this is an illustrative retention-prioritization exercise, not a forward-looking evaluation using unseen future subscribers.

### Part C Output Files

The following files are generated by `src/part_c_segmentation.py`:

- `outputs/kmeans_scores.csv` — Inertia and silhouette scores for different K values.
- `outputs/segment_profile.csv` — Segment sizes, averages, churn rates and recommended actions.
- `outputs/segments.csv` — Subscriber IDs, segment IDs and segment names.
- `outputs/correlation_matrix.csv` — Correlation matrix of selected features.
- `outputs/regression_comparison.csv` — Regression model performance comparison.
- `outputs/lasso_coefficients.csv` — Lasso feature coefficients.
- `outputs/stability_test.csv` — Model coefficient stability results.
- `outputs/retention_priority.csv` — Top 15 subscribers ranked by revenue at risk.
- `outputs/part_c_summary.json` — Summary of Part C results.

## Part D — LLM-Powered Support Copilot (38 Marks)

### 1. LLM Client and API Integration

Implemented a reusable LLM client in `src/llm_client.py`.

The client supports two modes:

- **Mock mode:** Uses the supplied `mock_llm.py` for testing without an external API.
- **Live mode:** Uses an API endpoint through `requests.post()`.

The API key and endpoint are read from environment variables. No API keys are stored directly in the source code.

The client includes:
- Retry handling for HTTP 429 rate-limit errors.
- A maximum of three retries.
- Exponential retry delay starting at 0.05 seconds.
- Clear error messages for HTTP 400, 401 and 404.
- A notice when the generated response reaches the token limit.

The tests covered missing authentication, an incorrect endpoint, short responses, conversation memory and rate-limit recovery.

**Test results:**
- 30 successful requests completed.
- 3 rate-limited requests recovered successfully.
- 33 total calls were made during the rate-limit test.

The memory test confirmed that the model could use previous conversation history to answer a question about information provided earlier.

### 2. Support Ticket Classification

Implemented ticket classification using LangChain's `ChatPromptTemplate`, prompt chaining and `StrOutputParser`.

Three classification approaches were tested:

1. Weak classification
2. Zero-shot classification
3. Few-shot classification

The few-shot prompt contains 13 labelled examples to help the model understand the ticket categories.

The categories are:
- Billing
- Signal
- Plan change
- Cancellation
- Other

**Classification results:**

| Method | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak | 0/146 | 0 | 0% |
| Zero-shot | 146/146 | 123 | 84.25% |
| Few-shot | 146/146 | 142 | 97.26% |

The few-shot approach performed best, achieving 97.26% accuracy.

Four tickets were incorrectly classified:

| Ticket | Expected | Predicted |
|---|---|---|
| T0041 | Plan change | Billing |
| T0094 | Cancellation | Signal |
| T0110 | Signal | Cancellation |
| T0136 | Signal | Cancellation |

These errors occurred because some tickets mentioned more than one issue. A ticket containing multiple intents can be difficult to classify using a single category.

Few-shot prompting improves accuracy by providing labelled examples. More detailed reasoning can increase token usage and response time, so the implementation uses a concise classification prompt rather than requesting lengthy reasoning for every ticket.

**Output:** `outputs/ticket_classification.csv`

### 3. Structured Ticket Extraction

Implemented structured ticket extraction using Pydantic and `PydanticOutputParser`.

The extracted fields are:

| Field | Description |
|---|---|
| ticket_id | Unique ticket identifier |
| subscriber_id | Subscriber identifier, if available |
| category | Ticket category |
| urgency | Urgency score from 1 to 5 |
| wants_refund | Whether the customer requests a refund |

Pydantic validates the extracted values and checks the required data types and constraints.

**Extraction results:**

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Readable tickets | 146 |
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Recovered rate-limit errors | 23 |

There were 32 first-attempt failures:
- 16 invalid JSON responses, including 12 responses with extra explanatory text and 4 unreadable tickets.
- 16 schema-validation failures, including 6 invalid urgency values and 10 invalid categories.

The retry process recovered 28 records. Four records remained for manual review.

**Output:** `outputs/ticket_extractions.jsonl`

### 4. Retrieval-Augmented Generation (RAG)

Implemented a policy assistant using ChromaDB and sentence-transformer embeddings.

The assistant retrieves relevant policy information before generating an answer. This helps keep responses grounded in the company's policy documents.

**Policy documents used:**

1. Cancellation policy
2. Plan change policy
3. Recharge and refund policy
4. Retention offers policy
5. Technical support policy

**Technical implementation:**

- Embedding model: `all-MiniLM-L6-v2`
- Vector database: ChromaDB
- Distance metric: Cosine similarity
- Storage: In-memory collection
- Chunking: Fixed-size character chunks with overlap
- Retrieval: Top-3 relevant chunks

The main configuration uses a chunk size of 400 characters and an overlap of 60 characters.

#### Retrieval Evaluation

The evaluation used 12 answerable policy questions and 4 out-of-scope questions.

For the 12 answerable questions, the 400/60 configuration achieved:

| Metric | Result |
|---|---:|
| Semantic Top-1 | 12/12 |
| Semantic Top-3 | 12/12 |
| Expected fact found in Top-3 | 12/12 |
| Keyword Top-1 | 12/12 |

All 12 expected policy files were retrieved correctly.

The similarity threshold was set to 0.32. The answerable questions had top similarity scores between 0.334 and 0.637. The four out-of-scope questions had scores between -0.047 and 0.304.

This allowed the assistant to reject questions that did not have sufficient policy support instead of generating unsupported answers.

#### Chunk Size Comparison

Two configurations are considered:

| Configuration | Chunk Size | Overlap |
|---|---:|---:|
| Main configuration | 400 | 60 |
| Comparison configuration | 200 | 30 |

The smaller configuration creates shorter chunks, while the larger configuration preserves more surrounding policy context.

The 400/60 configuration is used for the main policy assistant. A separate retrieval evaluation is required to report measured accuracy for 200/30; no comparison accuracy is claimed here because a separate completed result has not yet been verified.

**Evaluation outputs:**
- `outputs/rag_eval.csv`
- `outputs/policy_rag_evaluation.csv`

### 5. Policy Question Answering

The assistant retrieves relevant policy chunks and uses them to answer customer questions.

It was tested with:
- Recharge failure and refund questions
- Cancellation questions
- Plan change questions
- Retention offer questions
- Technical support questions
- Questions unrelated to company policies

The tests confirmed that policy-related questions received grounded answers and out-of-scope questions were rejected.

The assistant uses retrieved policy information instead of relying only on the language model's general knowledge.

### 6. Retention Co-pilot

Implemented a retention recommendation workflow that combines subscriber information, churn predictions, customer segmentation and policy retrieval.

The workflow follows these steps:

1. Read subscriber and recharge information from the SQLite database.
2. Generate subscriber features using the shared feature-engineering function.
3. Load the saved churn prediction model.
4. Generate churn probabilities.
5. Compare predictions with the saved test results.
6. Identify the subscriber's risk band.
7. Identify the subscriber's customer segment.
8. Retrieve relevant retention policy information.
9. Generate a structured retention brief using Pydantic.

#### Risk Classification

| Risk Band | Churn Probability |
|---|---|
| High | 0.40 or above |
| Medium | 0.20 to below 0.40 |
| Low | Below 0.20 |

#### Retention Offer Rules

The system applies the following rules:

| Condition | Recommended Action |
|---|---|
| High-risk subscriber with at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| Other high-risk subscriber with tenure of at least 12 months | 15% loyalty discount on the next 3 recharges |
| Other high-risk subscriber | Free add-on pack for 2 months |
| Medium- or low-risk subscriber | No retention offer; continue monitoring |

The failed-recharge condition is checked first, so it takes priority over the tenure-based offer.

#### Structured Retention Brief

Each brief contains:

- `subscriber_id`
- `risk_band`
- `recommended_action`
- `policy_source`

Pydantic validates the generated briefs to ensure the output follows the required structure.

**Retention brief results:**

| Metric | Result |
|---|---:|
| Total subscribers processed | 15 |
| Valid briefs | 15 |
| High risk | 14 |
| Medium risk | 1 |
| Low risk | 0 |

**Recommended action distribution:**

| Recommended Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on next 3 recharges | 4 |
| No retention offer | 1 |

All 15 generated retention briefs passed validation.

**Output:** `outputs/retention_briefs.jsonl`

### 7. Part D Files

| File | Purpose |
|---|---|
| `src/llm_client.py` | LLM API client and retry handling |
| `src/part_d_copilot.py` | Classification, extraction, RAG and retention workflow |
| `src/copilot.py` | Copilot functionality |
| `src/feature_engineering.py` | Shared subscriber feature generation |
| `outputs/ticket_classification.csv` | Ticket classification results |
| `outputs/ticket_extractions.jsonl` | Structured ticket extraction |
| `outputs/rag_eval.csv` | RAG retrieval evaluation |
| `outputs/policy_rag_evaluation.csv` | Policy question-answering evaluation |
| `outputs/retention_briefs.jsonl` | Validated retention briefs |

### 8. Limitations and Improvements

- Mock mode is useful for repeatable testing, but live API responses may vary.
- Ticket classification can make mistakes when a ticket contains multiple customer intents.
- Unreadable or repeatedly invalid extraction responses require manual review.
- RAG quality depends on the policy documents, chunk sizes, embeddings and similarity threshold.
- The current ChromaDB collection uses in-memory storage, so it must be rebuilt when the program starts again.
- Retention recommendations depend on the accuracy of the churn model and the available subscriber data.
- The system can be improved by using persistent vector storage, monitoring live model performance and evaluating more customer questions.
