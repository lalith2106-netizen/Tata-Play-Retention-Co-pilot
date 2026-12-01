
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF_DATE = pd.Timestamp("2026-03-31")

print("Loading datasets...")

df = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

print("Subscribers:", df.shape)
print("Recharges:", recharges.shape)

# Create recharge features

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

recharges["status"] = (
    recharges["status"].astype(str).str.strip().str.lower()
)

start_date = pd.Timestamp("2025-10-01")

recharges = recharges[
    (recharges["recharge_date"] >= start_date) &
    (recharges["recharge_date"] <= CUTOFF_DATE)
].copy()

successful = recharges[recharges["status"] == "success"]
failed = recharges[recharges["status"] == "failed"]

success_counts = successful.groupby("subscriber_id").size()
failed_counts = failed.groupby("subscriber_id").size()

last_success = successful.groupby("subscriber_id")[
    "recharge_date"
].max()

df["n_success_6m"] = (
    df["subscriber_id"].map(success_counts).fillna(0)
)

df["n_failed_6m"] = (
    df["subscriber_id"].map(failed_counts).fillna(0)
)

df["recency_days"] = (
    CUTOFF_DATE - df["subscriber_id"].map(last_success)
).dt.days

print("Subscribers without recharge recency:",
      df["recency_days"].isna().sum())

# Convert known numeric columns

numeric_columns = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = df[column].replace({
            "Yes": 1, "No": 0,
            "yes": 1, "no": 0,
            "True": 1, "False": 0,
            True: 1, False: 0
        })
        df[column] = pd.to_numeric(df[column], errors="coerce")

# Target

y = df["churned"]

if y.dtype == "object":
    y = (
        y.astype(str).str.strip().str.lower()
        .map({
            "yes": 1, "no": 0,
            "true": 1, "false": 0,
            "1": 1, "0": 0
        })
    )

if y.isna().any():
    raise ValueError("Invalid values found in churned column.")

y = y.astype(int)

# Leakage columns: future recharge and closure-request information
leakage_columns = [
    col for col in [
        "next_cycle_recharge_inr",
        "closure_request_logged"
    ] if col in df.columns
]

# Remove identifiers and target from predictors
drop_columns = [
    col for col in [
        "subscriber_id",
        "churned"
    ] if col in df.columns
]

X = df.drop(columns=drop_columns)

# Remove leakage from the production model
X = X.drop(
    columns=leakage_columns,
    errors="ignore"
)

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

print("\nChurn distribution:")
print(y.value_counts())

print("\nLeakage columns:", leakage_columns)

# Split: 20% test, then 25% validation from remaining 80%

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=0.25,
    random_state=42,
    stratify=y_trainval
)

print("\nSplit sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# Remove columns that are completely missing in training data
empty_columns = X_train.columns[X_train.isna().all()].tolist()

if empty_columns:
    print("Removing all-missing training features:", empty_columns)

X_train = X_train.drop(columns=empty_columns)
X_val = X_val.drop(columns=empty_columns)
X_test = X_test.drop(columns=empty_columns)

# Preprocessing based only on training columns

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

def create_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

def create_pipeline(model):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", model)
    ])

# Baseline

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

print("\nMajority baseline:")
print("Accuracy:", round(accuracy_score(y_val, baseline_predictions), 4))
print("F1:", round(f1_score(y_val, baseline_predictions, zero_division=0), 4))

# Logistic regression baseline

logistic_baseline = create_pipeline(
    LogisticRegression(max_iter=1000, random_state=42)
)

logistic_baseline.fit(X_train, y_train)
logistic_predictions = logistic_baseline.predict(X_val)

print("\nLogistic Regression baseline:")
print("Accuracy:", round(accuracy_score(y_val, logistic_predictions), 4))
print("Precision:", round(precision_score(y_val, logistic_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_val, logistic_predictions, zero_division=0), 4))
print("F1:", round(f1_score(y_val, logistic_predictions, zero_division=0), 4))

# Decision tree depth experiment

depth_results = []

for depth in range(1, 11):
    tree = create_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    tree.fit(X_train, y_train)

    train_accuracy = accuracy_score(
        y_train, tree.predict(X_train)
    )

    val_predictions = tree.predict(X_val)

    val_f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    depth_results.append({
        "depth": depth,
        "train_accuracy": train_accuracy,
        "validation_f1": val_f1
    })

pd.DataFrame(depth_results).to_csv(
    OUTPUT_DIR / "tree_depth_results.csv",
    index=False
)

print("\nDecision tree depth experiment:")
print(pd.DataFrame(depth_results).to_string(index=False))

# Unrestricted tree and default random forest

unrestricted_tree = create_pipeline(
    DecisionTreeClassifier(random_state=42)
)

unrestricted_tree.fit(X_train, y_train)

tree_train_accuracy = accuracy_score(
    y_train, unrestricted_tree.predict(X_train)
)
tree_val_f1 = f1_score(
    y_val, unrestricted_tree.predict(X_val), zero_division=0
)

print("\nUnrestricted Decision Tree:")
print("Training accuracy:", round(tree_train_accuracy, 4))
print("Validation F1:", round(tree_val_f1, 4))


default_forest = create_pipeline(
    RandomForestClassifier(random_state=42)
)

default_forest.fit(X_train, y_train)

forest_train_accuracy = accuracy_score(
    y_train, default_forest.predict(X_train)
)
forest_val_f1 = f1_score(
    y_val, default_forest.predict(X_val), zero_division=0
)

print("\nDefault Random Forest:")
print("Training accuracy:", round(forest_train_accuracy, 4))
print("Validation F1:", round(forest_val_f1, 4))

# Cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nTuning logistic regression...")

logistic_search = GridSearchCV(
    create_pipeline(
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

logistic_search.fit(X_train, y_train)

print("Logistic best parameters:", logistic_search.best_params_)
print("Logistic CV F1 mean:", round(logistic_search.best_score_, 4))
print(
    "Logistic CV F1 std:",
    round(
        logistic_search.cv_results_["std_test_score"][
            logistic_search.best_index_
        ],
        4
    )
)

print("\nTuning random forest...")

forest_search = GridSearchCV(
    create_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    ),
    {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

forest_search.fit(X_train, y_train)

print("Forest best parameters:", forest_search.best_params_)
print("Forest CV F1 mean:", round(forest_search.best_score_, 4))
print(
    "Forest CV F1 std:",
    round(
        forest_search.cv_results_["std_test_score"][
            forest_search.best_index_
        ],
        4
    )
)

# Save cross-validation results

pd.DataFrame(logistic_search.cv_results_).to_csv(
    OUTPUT_DIR / "logistic_cv_results.csv",
    index=False
)

pd.DataFrame(forest_search.cv_results_).to_csv(
    OUTPUT_DIR / "forest_cv_results.csv",
    index=False
)

# Preprocessing diagnostics

fitted_preprocessor = logistic_search.best_estimator_.named_steps["preprocessor"]

numeric_preprocessor = fitted_preprocessor.named_transformers_["numeric"]

numeric_imputer = numeric_preprocessor.named_steps["imputer"]
numeric_scaler = numeric_preprocessor.named_steps["scaler"]

feature_names = fitted_preprocessor.get_feature_names_out()

age_index = numeric_columns.index("age")
tenure_index = numeric_columns.index("tenure_months")

age_median = numeric_imputer.statistics_[age_index]
tenure_scaler_mean = numeric_scaler.mean_[tenure_index]

transformed_train = fitted_preprocessor.transform(X_train)

if hasattr(transformed_train, "toarray"):
    transformed_values = transformed_train.toarray()
else:
    transformed_values = np.asarray(transformed_train)

print("\nPREPROCESSING DIAGNOSTICS")
print("Transformed feature count:", len(feature_names))
print("Learned age median:", age_median)
print("Scaler tenure mean:", tenure_scaler_mean)
print("Full dataset tenure mean:", df["tenure_months"].mean())
print("Missing values after transformation:",
      np.isnan(transformed_values).sum())


# Compare validation business cost

candidate_models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "Random Forest": forest_search.best_estimator_
}

def calculate_cost(actual, predicted):
    missed_churners = np.sum((actual == 1) & (predicted == 0))
    needless_offers = np.sum((actual == 0) & (predicted == 1))

    return int(1200 * missed_churners + 300 * needless_offers)

validation_results = []

for name, model in candidate_models.items():
    probabilities = model.predict_proba(X_val)[:, 1]

    best_cost = float("inf")
    best_threshold = None

    for threshold in np.round(np.arange(0.10, 0.901, 0.05), 2):
        predictions = (probabilities >= threshold).astype(int)
        cost = calculate_cost(y_val.to_numpy(), predictions)

        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)

    validation_results.append({
        "model": name,
        "validation_cost": best_cost,
        "threshold": best_threshold
    })

validation_table = pd.DataFrame(validation_results)

validation_table.to_csv(
    OUTPUT_DIR / "validation_cost_results.csv",
    index=False
)

best_row = validation_table.loc[
    validation_table["validation_cost"].idxmin()
]

best_name = best_row["model"]
best_threshold = float(best_row["threshold"])
best_model = candidate_models[best_name]

print("\nSelected model:", best_name)
print("Validation cost:", best_row["validation_cost"])
print("Selected threshold:", best_threshold)

# Validation threshold curve for selected model

validation_probabilities = best_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.round(np.arange(0.10, 0.901, 0.05), 2):
    predictions = (validation_probabilities >= threshold).astype(int)

    threshold_results.append({
        "threshold": threshold,
        "cost": calculate_cost(y_val.to_numpy(), predictions)
    })

pd.DataFrame(threshold_results).to_csv(
    OUTPUT_DIR / "threshold_curve.csv",
    index=False
)

# Leakage experiment using a random forest
# This is diagnostic only, not the production model.

if leakage_columns:
    X_leak = df.drop(
        columns=["subscriber_id", "churned"],
        errors="ignore"
    ).replace([np.inf, -np.inf], np.nan)

    X_leak_train = X_leak.loc[X_train.index]
    X_leak_val = X_leak.loc[X_val.index]

    leak_empty = X_leak_train.columns[
        X_leak_train.isna().all()
    ].tolist()

    X_leak_train = X_leak_train.drop(columns=leak_empty)
    X_leak_val = X_leak_val.drop(columns=leak_empty)

    leak_numeric = X_leak_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    leak_categorical = X_leak_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    leak_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), leak_numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), leak_categorical)
    ])

    leak_model = Pipeline([
        ("preprocessor", leak_preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    leak_model.fit(X_leak_train, y_train)

    leak_predictions = leak_model.predict(X_leak_val)

    print("\nLeakage experiment validation:")
    print("Accuracy:", round(
        accuracy_score(y_val, leak_predictions), 4
    ))
    print("F1:", round(
        f1_score(y_val, leak_predictions, zero_division=0), 4
    ))

    no_leak_predictions = default_forest.predict(X_val)

    print("\nComparison without leakage:")
    print("Accuracy:", round(
        accuracy_score(y_val, no_leak_predictions), 4
    ))
    print("F1:", round(
        f1_score(y_val, no_leak_predictions, zero_division=0), 4
    ))

# Explain random forest features

forest_model = forest_search.best_estimator_

feature_names = forest_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = forest_model.named_steps[
    "classifier"
].feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

importance_table.to_csv(
    OUTPUT_DIR / "forest_feature_importance.csv",
    index=False
)

print("\nTop five forest features:")
print(importance_table.head(5).to_string(index=False))

# Logistic regression coefficient signs

logistic_model = logistic_search.best_estimator_

logistic_features = logistic_model.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = logistic_model.named_steps[
    "classifier"
].coef_[0]

coefficient_table = pd.DataFrame({
    "feature": logistic_features,
    "coefficient": coefficients
}).sort_values("coefficient", ascending=False)

coefficient_table.to_csv(
    OUTPUT_DIR / "logistic_coefficients.csv",
    index=False
)

print("\nLargest positive logistic coefficients:")
print(coefficient_table.head(3).to_string(index=False))

print("\nLargest negative logistic coefficients:")
print(coefficient_table.tail(3).to_string(index=False))

required_features = [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m"
]

print("\nRequired logistic coefficient signs:")

for feature in required_features:
    matching = coefficient_table[
        coefficient_table["feature"].str.endswith(feature)
    ]

    if not matching.empty:
        print(matching.to_string(index=False))
    else:
        print(feature, "not found")

# Test evaluation for both tuned models

test_results = []

for name, model in candidate_models.items():

    threshold = float(
        validation_table.loc[
            validation_table["model"] == name,
            "threshold"
        ].iloc[0]
    )

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    cost = calculate_cost(y_test.to_numpy(), predictions)

    test_results.append({
        "model": name,
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "business_cost": cost
    })

test_results_table = pd.DataFrame(test_results)

test_results_table.to_csv(
    OUTPUT_DIR / "test_model_comparison.csv",
    index=False
)

print("\nTEST RESULTS FOR BOTH MODELS")
print(test_results_table.to_string(index=False))


# Final evaluation of selected model

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)
test_auc = roc_auc_score(y_test, test_probabilities)
test_cost = calculate_cost(y_test.to_numpy(), test_predictions)

print("\nFINAL TEST RESULTS")
print("Model:", best_name)
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1:", round(test_f1, 4))
print("ROC-AUC:", round(test_auc, 4))
print("Business cost: INR", test_cost)
print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))

# Save model and reload it

model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(best_model, model_path)

reloaded_model = joblib.load(model_path)

reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= best_threshold
).astype(int)

print("\nReload prediction check:")
print("Probabilities match:",
      np.allclose(test_probabilities, reloaded_probabilities))
print("Class predictions match:",
      np.array_equal(test_predictions, reloaded_predictions))


# Save selected threshold

with open(OUTPUT_DIR / "churn_threshold.json", "w") as file:
    json.dump({
        "model": best_name,
        "threshold": best_threshold,
        "validation_cost": int(best_row["validation_cost"])
    }, file, indent=4)


# Save test scores for Part C

test_scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)


# Save compatibility copy if Part C needs prediction columns

churn_predictions = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "actual_churn": y_test.values,
    "churn_probability": test_probabilities,
    "predicted_churn": test_predictions
})

churn_predictions.to_csv(
    OUTPUT_DIR / "churn_predictions.csv",
    index=False
)

print("\nTest rows saved:", len(test_scores))
print("Test score columns:", test_scores.columns.tolist())