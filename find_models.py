"""Scan the raw CSVs and list drive models with enough failures to be worth modelling.

Use the output to choose TARGET_MODELS in config.py.
"""
import pandas as pd
from config import RAW_DIR

files = sorted(RAW_DIR.glob("*.csv"))
print("CSV files found:", len(files))

if len(files) > 0:
    print("First file:", files[0].name)
    print("Last file:", files[-1].name)

drive_failures = {}
drive_count = {}

for file in files:
    df = pd.read_csv(file, usecols=["serial_number", "model", "failure"])

    failures = df.groupby("model")["failure"].sum()
    for model, value in failures.items():
        drive_failures[model] = drive_failures.get(model, 0) + int(value)

    counts = df.groupby("model")["serial_number"].nunique()
    for model, value in counts.items():
        drive_count[model] = max(drive_count.get(model, 0), int(value))

result = pd.DataFrame({
    "failures": pd.Series(drive_failures),
    "max_drives_in_a_day": pd.Series(drive_count),
})
result = result[result["failures"] >= 30].sort_values("failures", ascending=False)

print(result.head(15))
