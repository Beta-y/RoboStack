"""Tests for Trainer and training utilities.

Run: pytest phase_02_deep_learning/module_03_training_engineering/code/tests/test_trainer.py -v
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from config import TrainingConfig
from lr_finder import LRFinder


# ─── Toy model and data for fast tests ──────────────────────────────────

class TinyMLP(nn.Module):
    """Small MLP for quick training tests."""
    def __init__(self, in_dim=10, hidden=16, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_toy_data(n_samples=200, in_dim=10, num_classes=3):
    """Generate synthetic classification data."""
    torch.manual_seed(42)
    X = torch.randn(n_samples, in_dim)
    y = torch.randint(0, num_classes, (n_samples,))
    return X, y


# ─── Tests ──────────────────────────────────────────────────────────────

class TestTrainingConfig:
    def test_default_values(self):
        cfg = TrainingConfig()
        assert cfg.model_name == "resnet18"
        assert cfg.batch_size == 128
        assert cfg.learning_rate == 0.1
        assert cfg.use_amp is True

    def test_to_dict(self):
        cfg = TrainingConfig(batch_size=256, learning_rate=0.01)
        d = cfg.to_dict()
        assert d["batch_size"] == 256
        assert d["learning_rate"] == 0.01
        assert isinstance(d["normalize_mean"], str)  # tuples become strings

    def test_from_dict(self):
        d = {"batch_size": 64, "learning_rate": 0.001, "use_amp": False}
        cfg = TrainingConfig.from_dict(d)
        assert cfg.batch_size == 64
        assert cfg.learning_rate == 0.001
        assert cfg.use_amp is False
        # Unknown keys should be ignored
        d_with_extra = {**d, "unknown_key": 999}
        cfg2 = TrainingConfig.from_dict(d_with_extra)
        assert cfg2.batch_size == 64

    def test_custom_config_roundtrip(self):
        cfg = TrainingConfig(
            optimizer="adamw",
            learning_rate=0.003,
            batch_size=32,
            use_amp=False,
        )
        d = cfg.to_dict()
        cfg2 = TrainingConfig.from_dict(d)
        assert cfg2.optimizer == "adamw"
        assert abs(cfg2.learning_rate - 0.003) < 1e-10
        assert cfg2.batch_size == 32


class TestLRFinder:
    def test_range_test_runs(self):
        model = TinyMLP()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-7)
        criterion = nn.CrossEntropyLoss()

        X, y = make_toy_data(200)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        finder = LRFinder(model, optimizer, criterion, torch.device("cpu"))
        finder.range_test(loader, end_lr=1.0, num_iter=20)

        assert len(finder.history["lr"]) > 0
        assert len(finder.history["loss"]) == len(finder.history["lr"])
        # First LR should be much smaller than last
        assert finder.history["lr"][0] < finder.history["lr"][-1]

    def test_suggest_returns_reasonable_lr(self):
        model = TinyMLP()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-7)
        criterion = nn.CrossEntropyLoss()

        X, y = make_toy_data(300)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        finder = LRFinder(model, optimizer, criterion, torch.device("cpu"))
        finder.range_test(loader, end_lr=1.0, num_iter=30)

        suggested = finder.suggest()
        assert 1e-6 < suggested < 1.0, f"Suggested LR {suggested} out of expected range"

    def test_reset_restores_state(self):
        model = TinyMLP()
        original_weights = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-7)
        criterion = nn.CrossEntropyLoss()

        X, y = make_toy_data(200)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        finder = LRFinder(model, optimizer, criterion, torch.device("cpu"))
        finder.range_test(loader, end_lr=1.0, num_iter=15)
        finder.reset()

        # Weights should be restored
        for k in original_weights:
            assert torch.allclose(
                original_weights[k], model.state_dict()[k], atol=1e-6
            ), f"Weight {k} not restored correctly"


class TestTrainer:
    def test_trainer_initialization(self):
        """Trainer should initialize without errors."""
        from trainer import Trainer

        cfg = TrainingConfig(
            num_epochs=2,
            use_amp=False,
            checkpoint_dir=tempfile.mkdtemp(),
        )
        model = TinyMLP()
        X, y = make_toy_data(200)
        train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(X[:50], y[:50]), batch_size=32)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        trainer = Trainer(cfg, model, train_loader, val_loader,
                          optimizer, scheduler, torch.device("cpu"))
        assert trainer.current_epoch == 0
        assert trainer.best_val_acc == 0.0

    def test_train_epoch_reduces_loss(self):
        """A single training epoch on toy data should reduce loss."""
        from trainer import Trainer

        cfg = TrainingConfig(
            num_epochs=1,
            use_amp=False,
            gradient_accumulation_steps=1,
            max_grad_norm=0.0,
            checkpoint_dir=tempfile.mkdtemp(),
        )
        model = TinyMLP()
        X, y = make_toy_data(200)
        train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(X[:50], y[:50]), batch_size=32)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        trainer = Trainer(cfg, model, train_loader, val_loader,
                          optimizer, None, torch.device("cpu"))

        # Get loss before
        model.eval()
        with torch.no_grad():
            loss_before = nn.CrossEntropyLoss()(model(X), y).item()

        # Train one epoch
        train_loss, train_acc = trainer.train_epoch()

        model.eval()
        with torch.no_grad():
            loss_after = nn.CrossEntropyLoss()(model(X), y).item()

        assert loss_after < loss_before, \
            f"Training did not reduce loss: {loss_before:.4f} → {loss_after:.4f}"

    def test_validate_returns_correct_types(self):
        from trainer import Trainer

        cfg = TrainingConfig(use_amp=False, checkpoint_dir=tempfile.mkdtemp())
        model = TinyMLP()
        X, y = make_toy_data(50)
        loader = DataLoader(TensorDataset(X, y), batch_size=16)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = Trainer(cfg, model, loader, loader,
                          optimizer, None, torch.device("cpu"))

        loss, acc = trainer.validate()
        assert isinstance(loss, float)
        assert isinstance(acc, float)
        assert 0.0 <= acc <= 100.0

    def test_save_and_load_checkpoint(self):
        from trainer import Trainer

        tmp_dir = tempfile.mkdtemp()
        cfg = TrainingConfig(
            num_epochs=2,
            use_amp=False,
            checkpoint_dir=tmp_dir,
            save_best_only=False,
        )
        model = TinyMLP()
        X, y = make_toy_data(100)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        trainer = Trainer(cfg, model, loader, loader,
                          optimizer, None, torch.device("cpu"))

        # Save checkpoint
        trainer.current_epoch = 5
        trainer.save_checkpoint("test.pt")

        # Verify file exists and can be loaded
        ckpt_path = Path(tmp_dir) / cfg.experiment_name / "test.pt"
        assert ckpt_path.exists()

        # Load into a new model
        model2 = TinyMLP()
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.01)
        trainer2 = Trainer(cfg, model2, loader, loader,
                           optimizer2, None, torch.device("cpu"))
        resumed_epoch = trainer2.load_checkpoint(ckpt_path)
        assert resumed_epoch == 6  # epoch 5 + 1

    def test_fit_runs(self):
        """Full fit loop should complete without errors."""
        from trainer import Trainer

        tmp_dir = tempfile.mkdtemp()
        cfg = TrainingConfig(
            num_epochs=2,
            use_amp=False,
            early_stopping_patience=0,
            checkpoint_dir=tmp_dir,
            save_best_only=True,
            save_last=False,
        )
        model = TinyMLP()
        X, y = make_toy_data(200)
        train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(X[:50], y[:50]), batch_size=32)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        trainer = Trainer(cfg, model, train_loader, val_loader,
                          optimizer, None, torch.device("cpu"))

        history = trainer.fit()

        assert len(history["train_loss"]) == 2
        assert len(history["val_loss"]) == 2
        assert history["train_acc"][-1] >= 0.0
