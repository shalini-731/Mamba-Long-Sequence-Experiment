
import torch
import torch.nn as nn


class MambaSSM(nn.Module):

    def __init__(self, input_dim=1, hidden_dim=64, state_dim=16):
        super(MambaSSM, self).__init__()

        self.hidden_dim = hidden_dim
        self.state_dim = state_dim

        # Project input into hidden representation
        self.input_projection = nn.Linear(
            input_dim, hidden_dim
        )

        # Generate selective parameters
        self.delta_projection = nn.Linear(
            hidden_dim, state_dim
        )

        self.B_projection = nn.Linear(
            hidden_dim, state_dim
        )

        self.C_projection = nn.Linear(
            hidden_dim, state_dim
        )

        # State transition parameters
        self.A = nn.Parameter(
            torch.randn(state_dim, hidden_dim) * 0.01
        )

        self.D = nn.Parameter(
            torch.ones(hidden_dim)
        )

        # Output projection
        self.output_projection = nn.Linear(
            hidden_dim, 1
        )

        self.activation = nn.SiLU()

    def forward(self, x):

        batch_size, sequence_length, _ = x.shape

        # Input projection
        u = self.activation(
            self.input_projection(x)
        )

        # Initial hidden state
        state = torch.zeros(
            batch_size,
            self.state_dim,
            device=x.device,
            dtype=x.dtype
        )

        outputs = []

        # Selective state-space processing
        for t in range(sequence_length):

            current_input = u[:, t, :]

            delta = torch.sigmoid(
                self.delta_projection(current_input)
            )

            B = torch.tanh(
                self.B_projection(current_input)
            )

            C = torch.tanh(
                self.C_projection(current_input)
            )

            # State transition
            transition = torch.exp(
                -delta
            )

            input_term = (
                delta * B
            )

            state = (
                transition * state
                + input_term
            )

            # Map state to hidden representation
            state_output = torch.matmul(
                state, self.A
            )

            output = (
                state_output
                + current_input * self.D
            )

            outputs.append(output)

        # Select final time-step representation
        final_output = outputs[-1]

        prediction = self.output_projection(
            final_output
        )

        return prediction
