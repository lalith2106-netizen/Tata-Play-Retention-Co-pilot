
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clean"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

RANDOM_STATE = 42

# Load data
df = pd.read_csv(DATA / "subscribers.csv")
test_scores = pd.read_csv(OUTPUT / "test_scores.csv")

print("Subscribers:", df.shape)
print("Test scores:", test_scores.shape)

# --------------------------------------------------
# 1. K-MEANS CLUSTERING
# --------------------------------------------------

cluster_cols = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

cluster_data = df[cluster_cols].apply(
    pd.to_numeric, errors="coerce"
)

cluster_data = cluster_data.fillna(
    cluster_data.median()
)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

scores = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = model.fit_predict(scaled_data)

    scores.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette_score(scaled_data, labels)
    })

scores_df = pd.DataFrame(scores)
scores_df.to_csv(OUTPUT / "kmeans_scores.csv", index=False)

print("\nK-means results:")
print(scores_df.round(3).to_string(index=False))

# Choose K=3 for a simple, interpretable three-segment solution.
# Compare its elbow and silhouette values with K=4 and K=5.
best_k = 3

kmeans = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=10
)

df["segment"] = kmeans.fit_predict(scaled_data)


# Segment profiles
profile = df.groupby("segment").agg(
    segment_size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

premium_segment = int(
    profile.loc[profile["mean_recharge"].idxmax(), "segment"]
)

at_risk_segment = int(
    profile.loc[profile["churn_rate"].idxmax(), "segment"]
)

def get_segment_name(segment):
    if segment == premium_segment:
        return "Premium"
    elif segment == at_risk_segment:
        return "At-Risk"
    return "Regular"

profile["segment_name"] = profile["segment"].apply(
    get_segment_name
)

actions = {
    "Premium": "Offer loyalty benefits and premium add-ons",
    "At-Risk": "Prioritize retention calls and suitable offers",
    "Regular": "Maintain engagement with regular communication"
}

profile["recommended_action"] = profile["segment_name"].map(actions)

profile.to_csv(
    OUTPUT / "segment_profile.csv",
    index=False
)

print("\nSegment profile:")
print(profile.round(3).to_string(index=False))

# Save exactly the required segment columns
segment_map = profile.set_index("segment")["segment_name"]

segments_output = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "segment_id": df["segment"],
    "segment_name": df["segment"].map(segment_map)
})

segments_output.to_csv(
    OUTPUT / "segments.csv",
    index=False
)
df = df.merge(
    segments_output[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Assign a new subscriber
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[cluster_cols])

# Calculate Euclidean distance to every centroid by hand
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_segment = int(np.argmin(distances))

# Confirm using KMeans predict
predicted_segment = int(kmeans.predict(new_scaled)[0])

print("\nNew subscriber:")
print("Input: tenure=4, hours=15, recharge=520")

print("\nDistances to all centroids:")
for segment_id, distance in enumerate(distances):
    print(f"Segment {segment_id}: {distance:.4f}")

print("\nNearest segment:", nearest_segment)
print("Predicted segment:", predicted_segment)
print("Hand calculation agrees:", nearest_segment == predicted_segment)

print(
    "Segment name:",
    profile.loc[
        profile["segment"] == predicted_segment,
        "segment_name"
    ].iloc[0]
)

print("\nNote: Cluster numbers are labels only; they have no ranking or order.")



# --------------------------------------------------
# 2. CORRELATION AND REGRESSION
# --------------------------------------------------

correlation_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = df[correlation_cols].corr()

correlation_matrix.to_csv(
    OUTPUT / "correlation_matrix.csv"
)

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

print("\nHighly correlated pairs above 0.9:")

for i in range(len(correlation_cols)):
    for j in range(i + 1, len(correlation_cols)):
        value = correlation_matrix.iloc[i, j]

        if abs(value) > 0.9:
            print(
                correlation_cols[i],
                "-",
                correlation_cols[j],
                ":",
                round(value, 3)
            )


# Use only non-churned subscribers for recharge prediction
regression_df = df[df["churned"] == 0].copy()

target = "next_cycle_recharge_inr"

# Use exactly the seven required features
feature_cols = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = regression_df[feature_cols]
y = regression_df[target]

if X.isna().any().any() or y.isna().any():
    raise ValueError("Missing values found in regression data.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nRegression split:")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features used:", feature_cols)


def make_pipeline(model):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])


# Linear Regression
linear_model = make_pipeline(LinearRegression())

linear_cv_scores = cross_val_score(
    linear_model,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_model.fit(X_train, y_train)

# Ridge GridSearchCV
alpha_grid = {
    "model__alpha": [
        0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
    ]
}

ridge_search = GridSearchCV(
    make_pipeline(Ridge()),
    alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

# Lasso GridSearchCV
lasso_search = GridSearchCV(
    make_pipeline(Lasso(max_iter=10000)),
    alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)


# Store the fitted models
fitted_models = {
    "Linear Regression": linear_model,
    "Ridge": ridge_search.best_estimator_,
    "Lasso": lasso_search.best_estimator_
}

# Evaluate all three models
regression_results = []

cv_results = {
    "Linear Regression": linear_cv_scores.mean(),
    "Ridge": ridge_search.best_score_,
    "Lasso": lasso_search.best_score_
}

alpha_results = {
    "Linear Regression": "Not applicable",
    "Ridge": ridge_search.best_params_["model__alpha"],
    "Lasso": lasso_search.best_params_["model__alpha"]
}

for name, model in fitted_models.items():

    predictions = model.predict(X_test)

    regression_results.append({
        "Model": name,
        "Best_Alpha": alpha_results[name],
        "CV_R2": cv_results[name],
        "Test_R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    })

regression_results_df = pd.DataFrame(regression_results)

regression_results_df.to_csv(
    OUTPUT / "regression_comparison.csv",
    index=False
)

print("\nRegression comparison:")
print(regression_results_df.to_string(index=False))

print("\nBest Ridge alpha:", ridge_search.best_params_["model__alpha"])
print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])


# Lasso coefficients
lasso_model = fitted_models["Lasso"]

lasso_report = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": lasso_model.named_steps["model"].coef_
})

lasso_report.to_csv(
    OUTPUT / "lasso_coefficients.csv",
    index=False
)

print("\nLasso coefficients:")
print(lasso_report.to_string(index=False))

removed_features = lasso_report.loc[
    np.isclose(lasso_report["Coefficient"], 0, atol=1e-8),
    "Feature"
].tolist()

print("\nFeatures removed by Lasso:")
print(removed_features)


# --------------------------------------------------
# 3. STABILITY TEST
# --------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

hours_index = feature_cols.index("hours_watched_per_week")

for seed in range(5):

    sample_X = X_train.sample(
        frac=0.8,
        random_state=seed
    )

    sample_y = y_train.loc[sample_X.index]

    linear = make_pipeline(LinearRegression())
    ridge = make_pipeline(Ridge(alpha=30))

    linear.fit(sample_X, sample_y)
    ridge.fit(sample_X, sample_y)

    linear_coefficients.append(
        linear.named_steps["model"].coef_[hours_index]
    )

    ridge_coefficients.append(
        ridge.named_steps["model"].coef_[hours_index]
    )

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

stability = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge"],
    "Hours_Coefficients": [
        linear_coefficients,
        ridge_coefficients
    ],
    "Population_Standard_Deviation": [
        linear_std,
        ridge_std
    ]
})

stability.to_csv(
    OUTPUT / "stability_test.csv",
    index=False
)

print("\nStability test:")
print("Linear Regression SD:", linear_std)
print("Ridge SD:", ridge_std)



# --------------------------------------------------
# 4. REVENUE AT RISK
# --------------------------------------------------

def find_column(data, possible_names):
    lower_map = {
        str(col).lower(): col for col in data.columns
    }

    for name in possible_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    return None


id_col = find_column(
    test_scores,
    ["subscriber_id", "id"]
)

prob_col = find_column(
    test_scores,
    [
        "churn_probability",
        "probability",
        "y_probability",
        "prob_1",
        "churn_prob"
    ]
)

actual_col = find_column(
    test_scores,
    ["churned", "y_true", "actual", "actual_churn"]
)

if id_col is None or prob_col is None or actual_col is None:
    raise ValueError(
        "Could not identify subscriber ID, churn probability "
        "and actual churn columns in outputs/test_scores.csv. "
        "Print test_scores.columns and check the column names."
    )


# Convert probability and actual outcome to numeric
scores_for_merge = test_scores[
    [id_col, prob_col, actual_col]
].copy()

scores_for_merge.columns = [
    "subscriber_id",
    "churn_probability",
    "churned_test"
]

scores_for_merge["churn_probability"] = pd.to_numeric(
    scores_for_merge["churn_probability"],
    errors="coerce"
)

scores_for_merge["churned_test"] = pd.to_numeric(
    scores_for_merge["churned_test"],
    errors="coerce"
)

# Merge Part B test subscribers with clean subscriber records
test_subscribers = scores_for_merge.merge(
    df,
    on="subscriber_id",
    how="inner"
)

if len(test_subscribers) != 480:
    raise ValueError(
        f"Expected 480 matched subscribers, found {len(test_subscribers)}"
    )

# Predict next-cycle recharge using the Ridge model
best_ridge = fitted_models["Ridge"]

revenue_X = test_subscribers[feature_cols]
predicted_recharge = best_ridge.predict(revenue_X)

test_subscribers["predicted_next_recharge_inr"] = np.maximum(
    predicted_recharge, 0
)

test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)

# Select the 15 highest revenue-at-risk subscribers
priority = test_subscribers.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15).copy()

priority_output = priority[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned_test"
]].rename(columns={
    "churned_test": "churned"
})

priority_output.to_csv(
    OUTPUT / "retention_priority.csv",
    index=False
)

print("\nTop 15 retention priorities:")
print(priority_output.to_string(index=False))

churned_count = int(priority_output["churned"].sum())

print("\nTop 15 revenue at risk:",
      round(priority_output["revenue_at_risk_inr"].sum(), 2))

print("Churned subscribers in top 15:", churned_count)
print("Top 15 rows:", len(priority_output))

if churned_count < 9:
    print("WARNING: Fewer than 9 subscribers in the top 15 actually churned.")

# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

summary = {
    "chosen_k": best_k,
    "premium_segment": premium_segment,
    "at_risk_segment": at_risk_segment,
    "regression_train_rows": len(X_train),
    "regression_test_rows": len(X_test),
    "linear_hours_coefficient_std": float(linear_std),
    "ridge_hours_coefficient_std": float(ridge_std),
    "top_15_churned_count": churned_count
}

with open(OUTPUT / "part_c_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\nPART C PIPELINE COMPLETED!")
