
import torch
import torch.nn as nn


class TransformerModel(nn.Module):

    def __init__(
        self,
        input_dim=1,
        hidden_dim=64,
        num_heads=4,
        num_layers=2
    ):
        super(TransformerModel, self).__init__()

        self.embedding = nn.Linear(
            input_dim, hidden_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_layer = nn.Linear(
            hidden_dim, 1
        )

    def forward(self, x):

        x = self.embedding(x)

        x = self.transformer(x)

        # Use the final time-step representation
        x = x[:, -1, :]

        return self.output_layer(x)
