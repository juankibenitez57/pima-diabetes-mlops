import os
import json
import warnings
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(BASE_DIR, "diabetes.csv")
MLRUNS_DIR = os.path.join(BASE_DIR, "mlruns")
EXPERIMENT_NAME = "pima_diabetes_classification"
REGISTERED_MODEL_NAME = "PimaDiabetesClassifier"


df = pd.read_csv(CSV_PATH)
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# 70 / 20 / 10
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp
)


zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class ZeroToNaN(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        Xc = X.copy()
        for c in self.columns:
            Xc[c] = Xc[c].replace(0, np.nan)
        return Xc


def build_pipeline(model, scale=False):
    steps = [
        ("zero_to_nan", ZeroToNaN(zero_as_missing_cols)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# EXPERIMENTO DE PRUEBA
smoke_model = build_pipeline(
    LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", C=1.0),
    scale=True,
)
smoke_model.fit(X_train, y_train)
smoke_preds = smoke_model.predict(X_val.head(5))
print("Predicciones experimento de prueba:", smoke_preds.tolist())


# EXPERIMENTOS COMPLETOS
# Aquí se usa un pequeño grid manual.
# Si quieres, lo puedes sustituir por GridSearchCV puro.
candidates = [
    (
        "logreg",
        {"C": 0.1},
        build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", C=0.1),
            scale=True,
        ),
    ),
    (
        "logreg",
        {"C": 1.0},
        build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", C=1.0),
            scale=True,
        ),
    ),
    (
        "logreg",
        {"C": 10.0},
        build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", C=10.0),
            scale=True,
        ),
    ),
    (
        "rf",
        {"n_estimators": 100, "max_depth": None, "min_samples_split": 2},
        build_pipeline(
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
            ),
            scale=False,
        ),
    ),
    (
        "rf",
        {"n_estimators": 200, "max_depth": 6, "min_samples_split": 2},
        build_pipeline(
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_estimators=200,
                max_depth=6,
                min_samples_split=2,
            ),
            scale=False,
        ),
    ),
    (
        "rf",
        {"n_estimators": 200, "max_depth": None, "min_samples_split": 10},
        build_pipeline(
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_estimators=200,
                max_depth=None,
                min_samples_split=10,
            ),
            scale=False,
        ),
    ),
    (
        "knn",
        {"n_neighbors": 5, "weights": "uniform"},
        build_pipeline(KNeighborsClassifier(n_neighbors=5, weights="uniform"), scale=True),
    ),
    (
        "knn",
        {"n_neighbors": 11, "weights": "distance"},
        build_pipeline(KNeighborsClassifier(n_neighbors=11, weights="distance"), scale=True),
    ),
]

results = []
fitted_models = []

for model_name, params, pipe in candidates:
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    test_pred = pipe.predict(X_test)

    val_m = compute_metrics(y_val, val_pred)
    test_m = compute_metrics(y_test, test_pred)

    results.append(
        {
            "model": model_name,
            "params_json": json.dumps(params),
            "val_accuracy": val_m["accuracy"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1"],
            "val_specificity": val_m["specificity"],
            "test_accuracy": test_m["accuracy"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_f1": test_m["f1"],
            "test_specificity": test_m["specificity"],
            "test_tn": test_m["tn"],
            "test_fp": test_m["fp"],
            "test_fn": test_m["fn"],
            "test_tp": test_m["tp"],
        }
    )

    fitted_models.append((model_name, params, pipe, val_m, test_m))


results_df = pd.DataFrame(results).sort_values(
    ["val_recall", "val_f1", "val_precision", "val_accuracy"],
    ascending=False,
).reset_index(drop=True)

results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)


# Registrar en MLflow los 3 mejores según criterio médico:
# 1) recall, 2) f1, 3) precision, 4) accuracy
mlflow.set_tracking_uri(f"file://{MLRUNS_DIR}")
mlflow.set_experiment(EXPERIMENT_NAME)

registered_versions = []
registry_summary = []

top_models = results_df.head(3).copy()

for rank, row in top_models.iterrows():
    model_name = row["model"]
    params = json.loads(row["params_json"])

    if model_name == "logreg":
        model = build_pipeline(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                C=float(params["C"]),
            ),
            scale=True,
        )
    elif model_name == "rf":
        model = build_pipeline(
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_estimators=int(params["n_estimators"]),
                max_depth=None if params["max_depth"] is None else int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
            ),
            scale=False,
        )
    else:
        model = build_pipeline(
            KNeighborsClassifier(
                n_neighbors=int(params["n_neighbors"]),
                weights=params["weights"],
            ),
            scale=True,
        )

    # reentrenar con train + val antes de registrar
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    model.fit(X_trainval, y_trainval)

    input_example = X.head(3)
    signature = infer_signature(input_example, model.predict(input_example))

    with mlflow.start_run(run_name=f"{model_name}_candidate_{rank+1}") as run:
        mlflow.log_params({"model_family": model_name, **params})
        mlflow.log_metric("selection_rank", float(rank + 1))

        for metric_col in [
            "val_accuracy",
            "val_precision",
            "val_recall",
            "val_f1",
            "val_specificity",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_specificity",
        ]:
            mlflow.log_metric(metric_col, float(row[metric_col]))

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=input_example,
            signature=signature,
        )

        model_uri = f"runs:/{run.info.run_id}/model"
        reg = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
        registered_versions.append(int(reg.version))
        registry_summary.append(
            {
                "run_id": run.info.run_id,
                "model_name": model_name,
                "params": params,
                "registered_version": int(reg.version),
            }
        )


with open(os.path.join(OUTPUT_DIR, "registered_models.json"), "w", encoding="utf-8") as f:
    json.dump(registry_summary, f, indent=2)


best_row = results_df.iloc[0]
best_version = registered_versions[0]

final_metrics = {
    "selected_model": best_row["model"],
    "selected_params": json.loads(best_row["params_json"]),
    "test_accuracy": float(best_row["test_accuracy"]),
    "test_precision": float(best_row["test_precision"]),
    "test_recall": float(best_row["test_recall"]),
    "test_f1": float(best_row["test_f1"]),
    "test_specificity": float(best_row["test_specificity"]),
    "test_confusion_matrix": {
        "tn": int(best_row["test_tn"]),
        "fp": int(best_row["test_fp"]),
        "fn": int(best_row["test_fn"]),
        "tp": int(best_row["test_tp"]),
    },
    "selected_mlflow_model_uri": f"models:/{REGISTERED_MODEL_NAME}/{best_version}",
}

with open(os.path.join(OUTPUT_DIR, "final_test_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(final_metrics, f, indent=2)

print("Proceso completado.")
print("Modelo seleccionado:")
print(json.dumps(final_metrics, indent=2))
