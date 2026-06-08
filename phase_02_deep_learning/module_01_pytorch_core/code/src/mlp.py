"""Reference implementation: MLP classifier for MNIST.

Simple 3-layer MLP as built in notebooks/02_code_along.ipynb.
Provides a clean, importable version for testing and reuse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Three-layer MLP for MNIST digit classification.

    Architecture: input(784) → fc1(256) → ReLU → fc2(128) → ReLU → fc3(10)
    Outputs unnormalized logits (CrossEntropyLoss includes softmax internally).
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden1: int = 256,
        hidden2: int = 128,
        num_classes: int = 10,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 28, 28) or (batch, 784)
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        elif x.dim() == 2:
            pass  # already flattened
        else:
            raise ValueError(f"Expected 2D or 4D input, got shape {x.shape}")

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)  # no softmax — CrossEntropyLoss handles it
        return x
