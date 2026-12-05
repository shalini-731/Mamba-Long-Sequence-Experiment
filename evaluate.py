
import os
import json
import time
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader

from models.mamba_ssm import MambaSSM
from models.transformer import TransformerModel
from models.lstm import LSTMModel


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEQUENCE_LENGTHS = [24, 48, 96, 168, 336, 720]

MODEL_NAMES = [
    "Mamba_SSM",
    "Transformer",
    "LSTM"
]

BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("results/comparison_graphs", exist_ok=True)

print("Experiment 2: Model Evaluation")
print("Device:", DEVICE)


# --------------------------------------------------
# 2. Load dataset and scaler
# --------------------------------------------------

df = pd.read_csv("results/processed_energy.csv")

values = df["Scaled_MW"].values.astype(np.float32)

scaler = joblib.load("results/scaler.pkl")

with open("results/split_info.json", "r") as file:
    split_info = json.load(file)

validation_end = split_info["validation_end"]

print("Dataset loaded successfully.")


# --------------------------------------------------
# 3. Test dataset
# --------------------------------------------------

class EnergyTestDataset(Dataset):

    def __init__(self, data, start_target, sequence_length):

        self.data = data
        self.sequence_length = sequence_length

        self.target_indices = list(
            range(
                max(start_target, sequence_length),
                len(data),
                24
            )
        )

    def __len__(self):
        return len(self.target_indices)

    def __getitem__(self, index):

        target_index = self.target_indices[index]

        x = self.data[
            target_index - self.sequence_length:target_index
        ]

        y = self.data[target_index]

        x = torch.tensor(
            x, dtype=torch.float32
        ).unsqueeze(-1)

        y = torch.tensor(
            [y], dtype=torch.float32
        )

        return x, y


# --------------------------------------------------
# 4. Model creation
# --------------------------------------------------

def create_model(model_name):

    if model_name == "Mamba_SSM":
        return MambaSSM()

    elif model_name == "Transformer":
        return TransformerModel()

    elif model_name == "LSTM":
        return LSTMModel()

    raise ValueError("Unknown model name")


# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate_model(model_name, sequence_length):

    model_path = (
        f"results/trained_models/"
        f"{model_name}_{sequence_length}.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    dataset = EnergyTestDataset(
        values,
        validation_end,
        sequence_length
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = create_model(model_name).to(DEVICE)

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )

    model.eval()

    predictions = []
    actual_values = []

    start_time = time.perf_counter()

    with torch.inference_mode():

        for x, y in loader:

            x = x.to(DEVICE)

            output = model(x)

            predictions.extend(
                output.cpu().numpy().reshape(-1)
            )

            actual_values.extend(
                y.numpy().reshape(-1)
            )

    inference_time = time.perf_counter() - start_time

    predictions = np.array(predictions).reshape(-1, 1)
    actual_values = np.array(actual_values).reshape(-1, 1)

    # Convert normalized values back to MW
    predictions_mw = scaler.inverse_transform(predictions)
    actual_mw = scaler.inverse_transform(actual_values)

    mae = np.mean(
        np.abs(actual_mw - predictions_mw)
    )

    rmse = np.sqrt(
        np.mean((actual_mw - predictions_mw) ** 2)
    )

    return {
        "Model": model_name,
        "Sequence_Length": sequence_length,
        "MAE_MW": round(float(mae), 4),
        "RMSE_MW": round(float(rmse), 4),
        "Inference_Time_Seconds": round(inference_time, 4),
        "Test_Samples": len(dataset)
    }


# --------------------------------------------------
# 6. Evaluate all 18 configurations
# --------------------------------------------------

results = []

for sequence_length in SEQUENCE_LENGTHS:

    print("\n" + "=" * 55)
    print(f"TESTING SEQUENCE LENGTH: {sequence_length} HOURS")
    print("=" * 55)

    for model_name in MODEL_NAMES:

        print(f"\nEvaluating {model_name}...")

        result = evaluate_model(
            model_name,
            sequence_length
        )

        results.append(result)

        print(
            f"MAE: {result['MAE_MW']:.2f} MW | "
            f"RMSE: {result['RMSE_MW']:.2f} MW | "
            f"Inference: {result['Inference_Time_Seconds']:.2f} seconds"
        )


# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nEvaluation completed successfully!")

print(results_df.to_string(index=False))


# --------------------------------------------------
# 8. Generate comparison graphs
# --------------------------------------------------

metrics = [
    ("MAE_MW", "MAE Comparison", "MAE (MW)"),
    ("RMSE_MW", "RMSE Comparison", "RMSE (MW)"),
    (
        "Inference_Time_Seconds",
        "Inference Time Comparison",
        "Inference Time (seconds)"
    )
]

for metric, title, ylabel in metrics:

    plt.figure(figsize=(11, 6))

    for model_name in MODEL_NAMES:

        model_data = results_df[
            results_df["Model"] == model_name
        ]

        plt.plot(
            model_data["Sequence_Length"],
            model_data[metric],
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.title(title)
    plt.xlabel("Sequence Length (Hours)")
    plt.ylabel(ylabel)

    plt.xticks(SEQUENCE_LENGTHS)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    filename = (
        f"results/comparison_graphs/"
        f"{metric}_comparison.png"
    )

    plt.savefig(filename, dpi=300)
    plt.close()

    print("Graph saved:", filename)


# --------------------------------------------------
# 9. Final summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("EXPERIMENT 2 EVALUATION FINISHED!")
print("=" * 55)

print("Results: results/model_comparison.csv")
print("Graphs: results/comparison_graphs/")
