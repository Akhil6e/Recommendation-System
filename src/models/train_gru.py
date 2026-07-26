"""Training loop for the GRU sequential recommender.

Reads all hyperparameters from config.yaml, tracks train/val loss per
epoch, evaluates validation NDCG@primary_k / MRR via the shared eval
harness, early-stops on validation NDCG@primary_k, and saves the best
checkpoint + a loss-curve plot.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config, load_config, set_all_seeds
from src.data.preprocess import load_processed
from src.eval.metrics import evaluate_model
from src.models.gru_model import GRURecommender


def make_recommend_fn(model: GRURecommender, input_seqs: dict, k: int, device: torch.device):
    """Builds a recommend_fn(user_idx) -> ranked item_idx list for the eval harness,
    masking the padding token and items already present in the input sequence."""

    def recommend_fn(user_idx: int):
        seq = input_seqs[user_idx]
        seq_t = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = model(seq_t).squeeze(0)
        logits = logits.clone()
        logits[0] = float("-inf")  # padding token is never a valid recommendation
        seen = set(int(i) for i in seq if i != 0)
        for item_idx in seen:
            logits[item_idx] = float("-inf")
        top_k = torch.topk(logits, k=min(k, logits.shape[0])).indices.tolist()
        return top_k

    return recommend_fn


def train(config: Config | None = None) -> dict:
    config = config or load_config()
    set_all_seeds(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_processed(config)
    num_items = dataset["id_maps"]["num_items"]
    gru_cfg = config.gru

    model = GRURecommender(
        num_items=num_items,
        embed_dim=gru_cfg.embed_dim,
        hidden_dim=gru_cfg.hidden_dim,
        num_layers=gru_cfg.num_layers,
        dropout=gru_cfg.dropout,
        use_attention=gru_cfg.use_attention,
    ).to(device)

    X = torch.tensor(dataset["train_X"], dtype=torch.long)
    y = torch.tensor(dataset["train_y"], dtype=torch.long)
    train_loader = DataLoader(
        TensorDataset(X, y), batch_size=gru_cfg.batch_size, shuffle=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=gru_cfg.learning_rate, weight_decay=gru_cfg.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    val_input_seqs = dataset["val_input_seqs"]
    val_relevant = dataset["val_relevant"]
    k_values = config.eval.k_values
    primary_k = config.eval.primary_k

    # A held-out slice of the training pairs stands in for "validation loss"
    # (a separate loss signal from the ranking metric used for early stopping).
    n_val_loss_samples = max(1, int(0.05 * len(X)))
    rng = np.random.default_rng(config.seed)
    val_loss_idx = rng.choice(len(X), size=n_val_loss_samples, replace=False)
    X_val_loss = X[val_loss_idx].to(device)
    y_val_loss = y[val_loss_idx].to(device)

    history = {"train_loss": [], "val_loss": [], "val_ndcg@k": [], "val_mrr": []}
    best_ndcg = -1.0
    best_state = None
    epochs_no_improve = 0

    model_path = config.path(config.artifacts.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, gru_cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_loss)
            val_loss = loss_fn(val_logits, y_val_loss).item()

        recommend_fn = make_recommend_fn(model, val_input_seqs, max(k_values), device)
        val_metrics = evaluate_model(recommend_fn, val_relevant, k_values)
        val_ndcg = val_metrics[f"ndcg@{primary_k}"]
        val_mrr = val_metrics["mrr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_ndcg@k"].append(val_ndcg)
        history["val_mrr"].append(val_mrr)

        print(
            f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
            f"| val_ndcg@{primary_k} {val_ndcg:.4f} | val_mrr {val_mrr:.4f}"
        )

        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= gru_cfg.early_stopping_patience:
                print(f"[train_gru] Early stopping at epoch {epoch} "
                      f"(no val_ndcg@{primary_k} improvement for {gru_cfg.early_stopping_patience} epochs).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), model_path)
    print(f"[train_gru] Saved best model (val_ndcg@{primary_k}={best_ndcg:.4f}) to {model_path}")

    plot_loss_curve(history, config.path("plots") / "loss_curve.png")
    return history


def plot_loss_curve(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(epochs, history["train_loss"], label="train_loss", color="#4C72B0")
    ax1.plot(epochs, history["val_loss"], label="val_loss", color="#DD8452")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("GRU training loss")
    ax1.legend()

    ax2.plot(epochs, history["val_ndcg@k"], label="val_ndcg@k", color="#55A868")
    ax2.plot(epochs, history["val_mrr"], label="val_mrr", color="#C44E52")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_title("GRU validation ranking metrics")
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[train_gru] Saved loss curve to {out_path}")


if __name__ == "__main__":
    train()
