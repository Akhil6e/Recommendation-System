"""Typed loader for config.yaml.

Every hyperparameter used anywhere in this project is read from
config.yaml through this module -- nothing is hardcoded in model or
training code, so a reviewer can see the exact settings used to produce
artifacts/results.json in one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class DataConfig:
    dataset: str
    min_interactions_per_user: int
    max_seq_len: int
    raw_dir: str
    processed_dir: str


@dataclass
class SVDConfig:
    n_factors: int
    n_epochs: int
    lr_all: float
    reg_all: float


@dataclass
class GRUConfig:
    embed_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int
    use_attention: bool = False


@dataclass
class EvalConfig:
    k_values: list[int]
    primary_k: int


@dataclass
class ServingConfig:
    host: str
    port: int
    default_k: int


@dataclass
class ArtifactsConfig:
    model_path: str
    id_maps_path: str
    results_path: str


@dataclass
class Config:
    seed: int
    data: DataConfig
    svd: SVDConfig
    gru: GRUConfig
    eval: EvalConfig
    serving: ServingConfig
    artifacts: ArtifactsConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def path(self, relative: str) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(relative)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate config.yaml into a typed Config object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found at {path}. This project reads all "
            "hyperparameters from config.yaml -- see CLAUDE.md Section 6."
        )
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    try:
        return Config(
            seed=raw["seed"],
            data=DataConfig(**raw["data"]),
            svd=SVDConfig(**raw["svd"]),
            gru=GRUConfig(**raw["gru"]),
            eval=EvalConfig(**raw["eval"]),
            serving=ServingConfig(**raw["serving"]),
            artifacts=ArtifactsConfig(**raw["artifacts"]),
            raw=raw,
        )
    except KeyError as e:
        raise KeyError(f"config.yaml is missing required key: {e}") from e


def set_all_seeds(seed: int) -> None:
    """Seed random, numpy, and torch (+ CUDA if present) for reproducibility."""
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
