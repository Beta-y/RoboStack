"""Learning Rate Finder — automatic LR range test.

Implements Leslie Smith's LR Range Test (2015): train for one epoch while
exponentially increasing LR from min_lr to max_lr, then plot loss vs LR
to find the optimal learning rate.

Reference: Smith "Cyclical Learning Rates for Training Neural Networks" (WACV 2017)
"""

import torch
import torch.nn as nn
import copy
import math


class LRFinder:
    """Learning rate range test.

    Usage:
        finder = LRFinder(model, optimizer, criterion, device)
        finder.range_test(train_loader, end_lr=10.0, num_iter=200)
        finder.plot()  # pick LR where loss is steepest descending
        suggested_lr = finder.suggest()  # or automatic suggestion
        finder.reset()  # restore model to pre-test state
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 criterion: nn.Module, device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

        # Save initial state
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(optimizer.state_dict())

        self.history: dict[str, list[float]] = {"lr": [], "loss": []}
        self.best_loss: float = float("inf")

    def range_test(
        self,
        train_loader: torch.utils.data.DataLoader,
        end_lr: float = 10.0,
        num_iter: int = 200,
        start_lr: float | None = None,
        smooth_f: float = 0.05,
    ) -> None:
        """Run LR range test for `num_iter` steps.

        LR increases exponentially from start_lr to end_lr.
        """
        if start_lr is None:
            start_lr = end_lr / 1000

        self.model.train()
        self.history = {"lr": [], "loss": []}
        self.best_loss = float("inf")

        # Calculate exponential growth factor
        growth_factor = (end_lr / start_lr) ** (1.0 / num_iter)

        lr = start_lr
        data_iter = iter(train_loader)
        running_loss = 0.0

        for step in range(num_iter):
            # Set LR for all param groups
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Get next batch (restart iterator if exhausted)
            try:
                data, target = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                data, target = next(data_iter)

            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)

            # Use smoothed loss for stability
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            # Exponential moving average smoothing
            running_loss = (1 - smooth_f) * running_loss + smooth_f * loss.item()
            smoothed_loss = running_loss / (1 - (1 - smooth_f) ** (step + 1))

            self.history["lr"].append(lr)
            self.history["loss"].append(smoothed_loss)

            if smoothed_loss < self.best_loss:
                self.best_loss = smoothed_loss

            # Stop if loss explodes (diverging)
            if step > 10 and smoothed_loss > 4 * self.best_loss:
                break

            lr *= growth_factor

    def suggest(self) -> float:
        """Suggest learning rate: point where loss decreases fastest, divided by 10."""
        if not self.history["loss"]:
            return 0.001

        # Find steepest descent point
        losses = self.history["loss"]
        min_loss_idx = losses.index(min(losses))
        # Suggest LR at ~10% of the minimum-loss point
        suggested_idx = max(int(min_loss_idx * 0.1), 1)
        return self.history["lr"][suggested_idx]

    def plot(self, ax=None, suggested: bool = True):
        """Plot loss vs LR on log scale. Optionally mark suggested LR."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(self.history["lr"], self.history["loss"])
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate (log scale)")
        ax.set_ylabel("Smoothed Loss")
        ax.set_title("LR Range Test", fontweight="bold")
        ax.grid(True, alpha=0.3)

        if suggested:
            sug = self.suggest()
            ax.axvline(x=sug, color="red", linestyle="--",
                       label=f"Suggested LR: {sug:.2E}")
            ax.legend()

        return ax

    def reset(self) -> None:
        """Restore model and optimizer to pre-test state."""
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
