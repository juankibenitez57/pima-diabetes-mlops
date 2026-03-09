import json
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

API_URL = "http://127.0.0.1:5001/invocations"
DATASET_PATH = "diabetes.csv"

df = pd.read_csv(DATASET_PATH)
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# Reproducir exactamente el split 70 / 20 / 10
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp
)

payload = {"dataframe_split": X_test.to_dict(orient="split")}
response = requests.post(API_URL, json=payload, timeout=60)
response.raise_for_status()

preds = response.json()["predictions"]

acc = accuracy_score(y_test, preds)
prec = precision_score(y_test, preds, zero_division=0)
rec = recall_score(y_test, preds, zero_division=0)
f1 = f1_score(y_test, preds, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
spec = tn / (tn + fp)

out = {
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "f1": f1,
    "specificity": spec,
    "confusion_matrix": {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    },
    "n_test": int(len(y_test)),
}

print(json.dumps(out, indent=2))
