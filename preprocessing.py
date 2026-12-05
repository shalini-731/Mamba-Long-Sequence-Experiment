
import os
import json
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

DATASET_PATH = os.path.join("dataset", "PJME_hourly.csv")
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("\nLoading PJME energy consumption dataset...")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "PJME_hourly.csv not found inside the dataset folder."
    )

df = pd.read_csv(DATASET_PATH)

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 3. Clean and prepare dataset
# --------------------------------------------------

df["Datetime"] = pd.to_datetime(df["Datetime"])
df["PJME_MW"] = pd.to_numeric(df["PJME_MW"], errors="coerce")

df = df.dropna(subset=["Datetime", "PJME_MW"])

# Sort records by date and time
df = df.sort_values("Datetime")

# Combine duplicate timestamps
df = df.groupby("Datetime", as_index=False)["PJME_MW"].mean()

df = df.reset_index(drop=True)

print("Dataset shape after cleaning:", df.shape)


# --------------------------------------------------
# 4. Chronological train-validation-test split
# --------------------------------------------------

total_records = len(df)

train_end = int(total_records * 0.70)
validation_end = int(total_records * 0.85)

print("\nDataset split:")
print("Training records:", train_end)
print("Validation records:", validation_end - train_end)
print("Testing records:", total_records - validation_end)


# --------------------------------------------------
# 5. Normalize using training data only
# --------------------------------------------------

scaler = MinMaxScaler()

training_values = df.loc[:train_end - 1, ["PJME_MW"]]

scaler.fit(training_values)

df["Scaled_MW"] = scaler.transform(df[["PJME_MW"]])


# --------------------------------------------------
# 6. Mark dataset sections
# --------------------------------------------------

df["Split"] = "Test"

df.loc[:train_end - 1, "Split"] = "Train"

df.loc[train_end:validation_end - 1, "Split"] = "Validation"


# --------------------------------------------------
# 7. Save processed dataset and scaler
# --------------------------------------------------

processed_path = os.path.join(RESULTS_DIR, "processed_energy.csv")
scaler_path = os.path.join(RESULTS_DIR, "scaler.pkl")

df.to_csv(processed_path, index=False)
joblib.dump(scaler, scaler_path)


# --------------------------------------------------
# 8. Save split information
# --------------------------------------------------

split_info = {
    "total_records": total_records,
    "train_end": train_end,
    "validation_end": validation_end,
    "train_percentage": 70,
    "validation_percentage": 15,
    "test_percentage": 15
}

with open(os.path.join(RESULTS_DIR, "split_info.json"), "w") as file:
    json.dump(split_info, file, indent=4)


# --------------------------------------------------
# 9. Display final information
# --------------------------------------------------

print("\nPreprocessing completed successfully!")

print("\nDate range:")
print("Start:", df["Datetime"].min())
print("End:", df["Datetime"].max())

print("\nSaved files:")
print(processed_path)
print(scaler_path)
print(os.path.join(RESULTS_DIR, "split_info.json"))

print("\nFirst five processed records:")
print(df.head())

print("\nExperiment 2 preprocessing is complete!")
