import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as sklearnpipeline
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.dummy import DummyClassifier                                                       
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Dataset import
Dataset = pd.read_csv("hotel_bookings.csv")

# EDA and data cleaning
Dataset = Dataset.drop_duplicates()

# Separating Feature and target data
Input = Dataset.drop(["reservation_status", "is_canceled", "reservation_status_date"], axis=1)
Target = Dataset["is_canceled"]

# Numerical and catagorical Data separation
cat_cols = Input.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
num_cols = Input.select_dtypes(include=np.number).columns.tolist()

# train test split
X_train, X_test, y_train, y_test = train_test_split(Input, Target, test_size=0.2, random_state=42, stratify=Target)

print("\nCLASS BALANCE (PROPORTIONS)")
print(Target.value_counts(normalize=True))
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)
baseline_f1 = f1_score(y_test, baseline_pred, average="macro", zero_division=0)
print(f"Baseline (most_frequent) Macro F1: {baseline_f1:.4f}")

# Numerical Data pipeline
Numerical_pipeline = sklearnpipeline(
    steps=[
        ("Impute_num", SimpleImputer(strategy="median")),
        ("Scaling", MinMaxScaler())
    ]
)
  
# Catagorical Data Pipeline
Categorical_pipeline = sklearnpipeline(
    steps=[
        ("Imputer_cat", SimpleImputer(strategy="most_frequent")),
        ("Encoding_cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ]
)

preprocessor_pipeline = ColumnTransformer(
    transformers=[
        ("num", Numerical_pipeline, num_cols),
        ("cat", Categorical_pipeline, cat_cols)
    ],
    remainder="drop"
)

# Object
lr = LogisticRegression(max_iter=2000)
dt = DecisionTreeClassifier(random_state=42)
rfc = RandomForestClassifier(random_state=42)
cvo = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

Main_pipeline_lr = Pipeline(
    steps=[
        ("preprocessing", preprocessor_pipeline),
        ("balancing", RandomOverSampler(random_state=42)),
        ("Model", lr)
    ]
)

Main_pipeline_dt = Pipeline(
    steps=[
        ("preprocessing", preprocessor_pipeline),
        ("balancing", RandomOverSampler(random_state=42)),
        ("Model", dt)
    ]
)

Main_pipeline_rfc = Pipeline(
    steps=[
        ("preprocessing", preprocessor_pipeline),
        ("balancing", RandomOverSampler(random_state=42)),
        ("Model", rfc)
    ]
)

lr_params = {
    "Model__C": [0.01, 0.1, 1, 10, 100],
    "Model__solver": ["lbfgs", "saga"],
    "Model__max_iter": [1000, 2000]
}

rfc_params = {
    "Model__n_estimators": [50, 100],
    "Model__max_depth": [5, 10, 15, 20, None],
    "Model__min_samples_split": [2, 5, 10],
    "Model__min_samples_leaf": [1, 2, 4, 8],
    "Model__max_features": ["sqrt", "log2", None],
    "Model__criterion": ["gini", "entropy"]
}

dt_params = {
    "Model__criterion": ["gini", "entropy"],
    "Model__max_depth": [3, 5, 10, 15, None],
    "Model__min_samples_split": [2, 5, 10],
    "Model__min_samples_leaf": [1, 2, 4, 8]
}

lr_grid = RandomizedSearchCV(
    estimator=Main_pipeline_lr,
    param_distributions=lr_params,
    n_iter=5,
    cv=cvo,
    scoring="f1_macro",
    n_jobs=-2,
    verbose=2,
    random_state=42
)

dt_grid = RandomizedSearchCV(
    estimator=Main_pipeline_dt,
    param_distributions=dt_params,
    n_iter=5,
    cv=cvo,
    scoring="f1_macro",
    n_jobs=-2,
    verbose=2,
    random_state=42
)

rfc_grid = RandomizedSearchCV(
    estimator=Main_pipeline_rfc,
    param_distributions=rfc_params,
    n_iter=5,
    cv=cvo,
    scoring="f1_macro",
    n_jobs=-2,
    verbose=2,
    random_state=42
)

print("Training Logistic Regression...")
lr_grid.fit(X_train, y_train)

print("Training Random Forest...")
rfc_grid.fit(X_train, y_train)

print("Training Decision Tree...")
dt_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION")
print("Best Parameters:", lr_grid.best_params_)
print("Best CV F1:", lr_grid.best_score_)

print("\nRANDOM FOREST")
print("Best Parameters:", rfc_grid.best_params_)
print("Best CV F1:", rfc_grid.best_score_)

print("\nDECISION TREE")
print("Best Parameters:", dt_grid.best_params_)
print("Best CV F1:", dt_grid.best_score_)

best_lr = lr_grid.best_estimator_
best_rfc = rfc_grid.best_estimator_
best_dt = dt_grid.best_estimator_

cv_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Decision Tree"
    ],
    "Best CV F1": [
        lr_grid.best_score_,
        rfc_grid.best_score_,
        dt_grid.best_score_
    ]
})

cv_results = cv_results.sort_values(
    by="Best CV F1",
    ascending=False
)

print("\nCROSS VALIDATION COMPARISON")
print(cv_results)

models = {
    "Logistic Regression": best_lr,
    "Random Forest": best_rfc,
    "Decision Tree": best_dt
}

results = []

for name, model in models.items():

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1",
    ascending=False
)

print("\nFINAL TEST SET COMPARISON")
print(results_df)

for name, model in models.items():

    y_pred = model.predict(X_test)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


best_model_name = results_df.iloc[0]["Model"]
best_pipeline = models[best_model_name]

model_filename = "best_hotel_booking_model.joblib"
joblib.dump(best_pipeline, model_filename)
print(f"\nSaved '{best_model_name}' pipeline to {model_filename}")

# Reload saved pipeline and predict a single new row
reloaded_pipeline = joblib.load(model_filename)
single_row = X_test.iloc[[0]]
single_prediction = reloaded_pipeline.predict(single_row)
print("Reloaded model single-row prediction:", single_prediction[0])