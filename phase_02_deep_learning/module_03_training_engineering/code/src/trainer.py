"""Generic Trainer class — config-driven training loop with AMP, checkpointing, logging.

Reference implementation for Module 2.3. Designed to be readable, reusable, and
demonstrate best practices for training engineering in robotics ML projects.
"""

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Optional, Callable
import logging
import time
import json

from config import TrainingConfig

logger = logging.getLogger(__name__)


class Trainer:
    """Config-driven training loop.

    Features:
    - Automatic mixed precision (AMP) with GradScaler
    - Gradient accumulation for effective large-batch training
    - Gradient clipping
    - Checkpoint save/load (best + last)
    - Optional WandB logging
    - Early stopping
    - LR scheduling with warmup

    Args:
        config: TrainingConfig dataclass.
        model: nn.Module (on correct device).
        train_loader, val_loader: DataLoaders.
        optimizer: Configured optimizer.
        scheduler: Configured LR scheduler.
        device: torch.device.
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
        device: torch.device,
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # AMP
        self.scaler = GradScaler("cuda", enabled=config.use_amp)

        # Tracking
        self.current_epoch: int = 0
        self.best_val_acc: float = 0.0
        self.best_val_loss: float = float("inf")
        self.epochs_without_improvement: int = 0
        self.history: dict[str, list[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "lr": [],
        }

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir) / config.experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Optional WandB
        self.wandb_run = None
        if config.use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=config.wandb_project,
                    name=config.experiment_name,
                    config=config.to_dict(),
                    reinit=True,
                )
            except ImportError:
                logger.warning("wandb not installed; logging disabled")

    # ─── Core training loop ─────────────────────────────────────────────

    def fit(self) -> dict:
        """Run full training loop. Returns history dict."""
        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            # LR step
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["lr"].append(current_lr)

            # Logging
            self._log_epoch(train_loss, train_acc, val_loss, val_acc, current_lr)

            # Checkpoint
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                if self.config.save_best_only:
                    self.save_checkpoint("best.pt")
            else:
                self.epochs_without_improvement += 1

            if self.config.save_last:
                self.save_checkpoint("last.pt")

            # Early stopping
            if (self.config.early_stopping_patience > 0 and
                    self.epochs_without_improvement >= self.config.early_stopping_patience):
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        self._cleanup()
        return self.history

    # ─── Single epoch ───────────────────────────────────────────────────

    def train_epoch(self) -> tuple[float, float]:
        """One training epoch with AMP + gradient accumulation. Returns (loss, acc%)."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        n_samples = 0

        self.optimizer.zero_grad()

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)

            # Forward with autocast
            with autocast("cuda", enabled=self.config.use_amp):
                output = self.model(data)
                loss = self.criterion(output, target)
                loss = loss / self.config.gradient_accumulation_steps

            # Backward with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient accumulation: only step every N batches
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                # Unscale before clipping
                self.scaler.unscale_(self.optimizer)
                if self.config.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Metrics (use unscaled loss for logging)
            with torch.no_grad():
                total_loss += loss.item() * self.config.gradient_accumulation_steps * data.size(0)
                correct += output.argmax(1).eq(target).sum().item()
                n_samples += data.size(0)

            # Batch-level logging
            if (batch_idx + 1) % self.config.log_interval == 0:
                logger.debug(
                    f"Epoch {self.current_epoch+1} | Batch {batch_idx+1} | "
                    f"Loss: {loss.item() * self.config.gradient_accumulation_steps:.4f}"
                )

        return total_loss / n_samples, 100.0 * correct / n_samples

    # ─── Validation ─────────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        """Validation epoch. Returns (loss, acc%)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        n_samples = 0

        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)

            with autocast("cuda", enabled=self.config.use_amp):
                output = self.model(data)
                loss = self.criterion(output, target)

            total_loss += loss.item() * data.size(0)
            correct += output.argmax(1).eq(target).sum().item()
            n_samples += data.size(0)

        return total_loss / n_samples, 100.0 * correct / n_samples

    # ─── Checkpoint ─────────────────────────────────────────────────────

    def save_checkpoint(self, filename: str) -> None:
        path = self.checkpoint_dir / filename
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "history": self.history,
            "config": self.config.to_dict(),
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str | Path) -> int:
        """Load checkpoint. Returns epoch to resume from."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        self.history = checkpoint.get("history", {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [],
        })
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint.get("epoch", -1) + 1
        logger.info(f"Checkpoint loaded from {path} (resume at epoch {self.current_epoch})")
        return self.current_epoch

    # ─── Helpers ────────────────────────────────────────────────────────

    def _log_epoch(self, train_loss, train_acc, val_loss, val_acc, lr):
        msg = (
            f"Epoch {self.current_epoch+1:3d}/{self.config.num_epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% | "
            f"LR: {lr:.2E}"
        )
        logger.info(msg)

        if self.wandb_run is not None:
            import wandb
            wandb.log({
                "train/loss": train_loss, "train/acc": train_acc,
                "val/loss": val_loss, "val/acc": val_acc,
                "lr": lr, "epoch": self.current_epoch,
            })

    def _cleanup(self) -> None:
        if self.wandb_run is not None:
            import wandb
            wandb.finish()
