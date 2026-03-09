import requests
import pandas as pd

API_URL = "http://127.0.0.1:5001/invocations"

df = pd.read_csv("diabetes.csv").drop(columns=["Outcome"]).head(5)
payload = {"dataframe_split": df.to_dict(orient="split")}

response = requests.post(API_URL, json=payload, timeout=60)
response.raise_for_status()

print(response.json())
