"""Training configuration dataclass — single source of truth for all hyperparameters.

Designed to be serializable (YAML/JSON), type-safe, and easy to sweep.
"""

from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class TrainingConfig:
    """Complete training configuration.

    Split into logical groups for readability. All fields have sensible defaults
    for CIFAR-10 training, but should be overridden for your specific task.
    """

    # ─── Model ──────────────────────────────────────────────────────────
    model_name: str = "resnet18"
    num_classes: int = 10
    in_channels: int = 3

    # ─── Data ───────────────────────────────────────────────────────────
    dataset: str = "cifar10"
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 2
    pin_memory: bool = True

    # Image transforms
    image_size: int = 32
    random_crop_padding: int = 4
    random_horizontal_flip: bool = True
    normalize_mean: tuple[float, ...] = (0.4914, 0.4822, 0.4465)
    normalize_std: tuple[float, ...] = (0.2470, 0.2435, 0.2616)

    # ─── Optimizer ──────────────────────────────────────────────────────
    optimizer: Literal["sgd", "adam", "adamw"] = "sgd"
    learning_rate: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    betas: tuple[float, float] = (0.9, 0.999)

    # ─── Scheduler ──────────────────────────────────────────────────────
    scheduler: Literal["cosine", "step", "plateau", "onecycle"] = "cosine"
    scheduler_step_size: int = 30  # for StepLR
    scheduler_gamma: float = 0.1   # for StepLR
    scheduler_T_max: int = 200     # for CosineAnnealingLR
    scheduler_patience: int = 10   # for ReduceLROnPlateau
    warmup_epochs: int = 5

    # ─── Training loop ──────────────────────────────────────────────────
    num_epochs: int = 200
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0  # gradient clipping
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.001

    # ─── Mixed Precision ────────────────────────────────────────────────
    use_amp: bool = True
    amp_dtype: str = "float16"  # "float16" or "bfloat16"

    # ─── Logging & Checkpoint ───────────────────────────────────────────
    experiment_name: str = "baseline"
    log_interval: int = 50  # log every N batches
    eval_interval: int = 1  # validate every N epochs
    use_wandb: bool = False
    wandb_project: str = "robostack"
    checkpoint_dir: str = "./checkpoints"
    save_best_only: bool = True
    save_last: bool = True

    # ─── Distributed (single-GPU by default) ────────────────────────────
    distributed: bool = False
    world_size: int = 1
    local_rank: int = 0

    # ─── Reproducibility ────────────────────────────────────────────────
    seed: int = 42
    deterministic: bool = False  # torch.use_deterministic_algorithms()

    def to_dict(self) -> dict:
        """Serialize to dict for WandB / YAML logging."""
        return {
            k: str(v) if isinstance(v, tuple) else v
            for k, v in self.__dict__.items()
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingConfig":
        """Create from dict (e.g., loaded YAML)."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
