"""LSTM sequence predictor for robot joint angle trajectory forecasting.

Implements a stacked LSTM with optional bidirectional support. Designed for
tasks like: given 50 past joint angle frames, predict the next 10 frames.

Reference: Hochreiter & Schmidhuber "Long Short-Term Memory" (1997)
"""

import torch
import torch.nn as nn


class LSTMPredictor(nn.Module):
    """Multi-layer LSTM for sequence-to-sequence prediction.

    Args:
        input_dim: Number of input features per time step (e.g. 6 for 6-DOF joint angles).
        hidden_dim: LSTM hidden state dimension.
        num_layers: Number of stacked LSTM layers.
        output_dim: Number of output features per time step (defaults to input_dim).
        dropout: Dropout between LSTM layers (ignored if num_layers == 1).
        bidirectional: If True, use bidirectional LSTM.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int | None = None,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.fc = nn.Linear(hidden_dim * self.num_directions, output_dim)

    def forward(
        self,
        x: torch.Tensor,  # (batch, seq_len, input_dim)
        h0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the next time step for each input position.

        Returns:
            output: (batch, seq_len, output_dim) — prediction per time step.
        """
        batch_size = x.size(0)

        if h0 is None:
            h0 = torch.zeros(
                self.num_layers * self.num_directions,
                batch_size,
                self.hidden_dim,
                device=x.device,
            )
            c0 = torch.zeros_like(h0)
            h0 = (h0, c0)

        lstm_out, _ = self.lstm(x, h0)  # (batch, seq_len, hidden * directions)
        output = self.fc(lstm_out)
        return output


class LSTMAutoregressive(nn.Module):
    """Autoregressive LSTM: predict future trajectory given a seed sequence.

    Given `seed_len` input frames, predicts `pred_len` future frames
    autoregressively (each prediction becomes input for the next step).

    Args:
        input_dim: Features per frame (e.g. DOF count).
        hidden_dim: LSTM hidden size.
        num_layers: Stacked LSTM count.
        seed_len: Number of input (context) frames.
        pred_len: Number of output (predicted) frames.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 2,
        seed_len: int = 50,
        pred_len: int = 10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seed_len = seed_len
        self.pred_len = pred_len

        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True
        )
        self.decoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True
        )
        self.proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seed_len, input_dim) — context/seed frames.

        Returns:
            preds: (batch, pred_len, input_dim) — predicted future frames.
        """
        batch = x.size(0)
        device = x.device

        # Encode the seed sequence → hidden state
        _, (h, c) = self.encoder(x)

        # Autoregressive decoding
        preds = []
        dec_input = x[:, -1:, :]  # start from last seed frame

        for _ in range(self.pred_len):
            dec_out, (h, c) = self.decoder(dec_input, (h, c))
            dec_out = self.proj(dec_out)  # (batch, 1, input_dim)
            preds.append(dec_out)
            dec_input = dec_out  # feed prediction as next input

        return torch.cat(preds, dim=1)
