
import torch
import torch.nn as nn


class LSTMModel(nn.Module):

    def __init__(
        self,
        input_dim=1,
        hidden_dim=64,
        num_layers=2
    ):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )

        self.output_layer = nn.Linear(
            hidden_dim, 1
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        # Use the final time-step output
        final_output = output[:, -1, :]

        prediction = self.output_layer(final_output)

        return prediction
