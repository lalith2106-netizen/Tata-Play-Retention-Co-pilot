
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score
from sklearn.model_selection import train_test_split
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

profile["segment_name"] = profile["segment"].apply(
    lambda x: "Premium" if x == premium_segment
    else "At-Risk" if x == at_risk_segment
    else "Regular"
)

profile.to_csv(OUTPUT / "segment_profile.csv", index=False)

print("\nSegment profile:")
print(profile.round(3).to_string(index=False))

# Save all subscriber segment assignments
df.to_csv(OUTPUT / "segments.csv", index=False)

# Assign the new subscriber
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[cluster_cols])
predicted_segment = int(kmeans.predict(new_scaled)[0])

print("\nNew subscriber:")
print("Input: tenure=4, hours=15, recharge=520")
print("Assigned segment:", predicted_segment)
print(
    "Segment name:",
    profile.loc[
        profile["segment"] == predicted_segment,
        "segment_name"
    ].iloc[0]
)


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

exclude_cols = [
    "subscriber_id",
    target,
    "churned",
    "segment"
]

feature_cols = [
    col for col in regression_df.select_dtypes(
        include=np.number
    ).columns
    if col not in exclude_cols
]

X = regression_df[feature_cols]
y = regression_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nRegression split:")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

models = {
    "Linear Regression": make_pipeline(LinearRegression()),
    "Ridge": make_pipeline(Ridge(alpha=10.0)),
    "Lasso": make_pipeline(Lasso(alpha=1.0, max_iter=20000))
} 

regression_results = []
fitted_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    fitted_models[name] = model

    regression_results.append({
        "Model": name,
        "Alpha": 1.0 if name == "Ridge"
        else 0.01 if name == "Lasso"
        else "Not applicable",
        "Test_R2": r2_score(y_test, predictions)
    })

regression_results_df = pd.DataFrame(regression_results)

regression_results_df.to_csv(
    OUTPUT / "regression_comparison.csv",
    index=False
)

print("\nRegression comparison:")
print(regression_results_df.to_string(index=False))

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

print("\nFeatures removed by Lasso:")
print(
    lasso_report.loc[
        np.isclose(lasso_report["Coefficient"], 0),
        "Feature"
    ].tolist()
)

# --------------------------------------------------
# 3. STABILITY TEST
# --------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

hours_index = feature_cols.index("hours_watched_per_week")

for seed in range(5):

    sample_X, _, sample_y, _ = train_test_split(
        X_train,
        y_train,
        train_size=0.80,
        random_state=seed + 100
    )

    linear = make_pipeline(LinearRegression())
    ridge = make_pipeline(Ridge(alpha=10.0))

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

scores_for_merge[prob_col] = pd.to_numeric(
    scores_for_merge[prob_col], errors="coerce"
)

scores_for_merge[actual_col] = pd.to_numeric(
    scores_for_merge[actual_col], errors="coerce"
)

# Merge Part B test subscribers with their clean subscriber records
test_subscribers = scores_for_merge.merge(
    df,
    left_on=id_col,
    right_on="subscriber_id",
    how="inner"
)

if len(test_subscribers) != 480:
    raise ValueError(
        f"Expected 480 matched test subscribers, "
        f"but found {len(test_subscribers)}. "
        "Check the subscriber IDs in test_scores.csv."
    )

# Predict next-cycle recharge using the fitted Ridge model
best_ridge = fitted_models["Ridge"]

revenue_X = test_subscribers[feature_cols]
predicted_recharge = best_ridge.predict(revenue_X)

test_subscribers["predicted_next_recharge"] = np.maximum(
    predicted_recharge, 0
)

test_subscribers["revenue_at_risk"] = (
    test_subscribers[prob_col]
    * test_subscribers["predicted_next_recharge"]
)

priority = test_subscribers.sort_values(
    "revenue_at_risk",
    ascending=False
).head(15).copy()

priority["actual_churned"] = priority[actual_col]

priority.to_csv(
    OUTPUT / "retention_priority.csv",
    index=False
)

print("\nTop 15 retention priorities:")
print(
    priority[
        [
            "subscriber_id",
            "revenue_at_risk",
            "actual_churned"
        ]
    ].to_string(index=False)
)

churned_count = int(priority["actual_churned"].sum())

print("\nChurned subscribers in top 15:", churned_count)
print("Top 15 rows:", len(priority))

if churned_count < 9:
    print(
        "NOTE: The top 15 contain fewer than 9 churned subscribers. "
        "Do not change the ranking using actual outcomes; report "
        "the genuine result."
    )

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
