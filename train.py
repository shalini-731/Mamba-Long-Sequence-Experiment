
import os
import time
import random
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from models.mamba_ssm import MambaSSM
from models.transformer import TransformerModel
from models.lstm import LSTMModel


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEQUENCE_LENGTHS = [24, 48, 96, 168, 336, 720]

EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 0.001
WINDOW_STRIDE = 24

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("results/trained_models", exist_ok=True)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print("Experiment 2: Long Sequence Training")
print("Device:", DEVICE)
print("Sequence lengths:", SEQUENCE_LENGTHS)


# --------------------------------------------------
# 2. Load processed dataset
# --------------------------------------------------

df = pd.read_csv("results/processed_energy.csv")

values = df["Scaled_MW"].values.astype(np.float32)

split_info = joblib.load if False else None

import json

with open("results/split_info.json", "r") as file:
    split_info = json.load(file)

train_end = split_info["train_end"]
validation_end = split_info["validation_end"]

print("\nDataset loaded successfully.")
print("Total records:", len(values))


# --------------------------------------------------
# 3. Dataset for long input sequences
# --------------------------------------------------

class EnergyDataset(Dataset):

    def __init__(
        self,
        data,
        start_target,
        end_target,
        sequence_length,
        stride=24
    ):

        self.data = data
        self.sequence_length = sequence_length

        first_target = max(
            start_target,
            sequence_length
        )

        self.target_indices = list(
            range(first_target, end_target, stride)
        )

    def __len__(self):
        return len(self.target_indices)

    def __getitem__(self, index):

        target_index = self.target_indices[index]

        x = self.data[
            target_index - self.sequence_length:target_index
        ]

        y = self.data[target_index]

        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor([y], dtype=torch.float32)

        return x, y


# --------------------------------------------------
# 4. Define model selection
# --------------------------------------------------

def create_model(model_name):

    if model_name == "Mamba_SSM":
        return MambaSSM()

    elif model_name == "Transformer":
        return TransformerModel()

    elif model_name == "LSTM":
        return LSTMModel()

    else:
        raise ValueError("Unknown model name")


MODEL_NAMES = [
    "Mamba_SSM",
    "Transformer",
    "LSTM"
]


# --------------------------------------------------
# 5. Training function
# --------------------------------------------------

def train_model(
    model_name,
    sequence_length,
    train_loader,
    validation_loader
):

    model = create_model(model_name).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    best_validation_loss = float("inf")

    for epoch in range(EPOCHS):

        model.train()

        total_train_loss = 0.0

        for x, y in train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(x)

            loss = criterion(predictions, y)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        # Validation
        model.eval()

        total_validation_loss = 0.0

        with torch.inference_mode():

            for x, y in validation_loader:

                x = x.to(DEVICE)
                y = y.to(DEVICE)

                predictions = model(x)

                loss = criterion(predictions, y)

                total_validation_loss += loss.item()

        average_validation_loss = (
            total_validation_loss / max(len(validation_loader), 1)
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {average_train_loss:.6f} | "
            f"Validation Loss: {average_validation_loss:.6f}"
        )

        if average_validation_loss < best_validation_loss:

            best_validation_loss = average_validation_loss

            model_path = (
                f"results/trained_models/"
                f"{model_name}_{sequence_length}.pth"
            )

            torch.save(model.state_dict(), model_path)

    training_time = time.perf_counter() - start_time

    print(
        f"{model_name} training completed in "
        f"{training_time:.2f} seconds."
    )

    return training_time, best_validation_loss


# --------------------------------------------------
# 6. Train all models at all sequence lengths
# --------------------------------------------------

results = []

for sequence_length in SEQUENCE_LENGTHS:

    print("\n" + "=" * 60)
    print(f"SEQUENCE LENGTH: {sequence_length} HOURS")
    print("=" * 60)

    train_dataset = EnergyDataset(
        values,
        sequence_length,
        train_end,
        sequence_length,
        WINDOW_STRIDE
    )

    validation_dataset = EnergyDataset(
        values,
        train_end,
        validation_end,
        sequence_length,
        WINDOW_STRIDE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    for model_name in MODEL_NAMES:

        print("\nTraining model:", model_name)

        training_time, validation_loss = train_model(
            model_name,
            sequence_length,
            train_loader,
            validation_loader
        )

        results.append({
            "Model": model_name,
            "Sequence_Length": sequence_length,
            "Training_Time_Seconds": round(training_time, 4),
            "Best_Validation_Loss": round(validation_loss, 6)
        })


# --------------------------------------------------
# 7. Save training results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/training_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("ALL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSaved training results:")
print("results/training_comparison.csv")
