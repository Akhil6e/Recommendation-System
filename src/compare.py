"""Runs every trained model through the same evaluation harness on the
same held-out test set and writes the comparison to artifacts/results.json
(and plots/metric_comparison.png). This is what makes the SVD-vs-GRU
comparison in the README fair and reproducible.

Id-space note: SVD and Popularity operate on raw MovieLens ids (that's
what `surprise` and the raw interaction counts use); the GRU operates on
the contiguous 0/1-indexed ids built in src/data/preprocess.py. The test
set built by preprocess.py (`test_relevant`) is in index space, so a raw
-id mirror is derived here via the id maps for SVD/Popularity.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import Config, load_config, set_all_seeds
from src.data.preprocess import load_processed
from src.eval.metrics import evaluate_model
from src.models.baseline_svd import train_svd_baseline
from src.models.popularity import PopularityRecommender


def _build_raw_test_dict(test_relevant: dict, idx_to_user_id: dict, idx_to_item_id: dict) -> dict:
    return {
        idx_to_user_id[u_idx]: {idx_to_item_id[i_idx] for i_idx in items}
        for u_idx, items in test_relevant.items()
    }


def evaluate_svd(dataset: dict, config: Config) -> dict:
    svd = train_svd_baseline(config)
    id_maps = dataset["id_maps"]
    test_dict_raw = _build_raw_test_dict(
        dataset["test_relevant"], id_maps["idx_to_user_id"], id_maps["idx_to_item_id"]
    )
    max_k = max(config.eval.k_values)

    def recommend_fn(user_id):
        return svd.recommend_ids(user_id, k=max_k)

    print("[compare] Evaluating SVD baseline...")
    return evaluate_model(recommend_fn, test_dict_raw, config.eval.k_values)


def evaluate_popularity(dataset: dict, config: Config) -> dict:
    id_maps = dataset["id_maps"]
    test_dict_raw = _build_raw_test_dict(
        dataset["test_relevant"], id_maps["idx_to_user_id"], id_maps["idx_to_item_id"]
    )
    max_k = max(config.eval.k_values)

    pop = PopularityRecommender().fit_from_counts(dataset["item_popularity"])
    user_seen = dataset["svd_train_df"].groupby("user_id")["item_id"].apply(set).to_dict()

    def recommend_fn(user_id):
        return pop.recommend(user_id, k=max_k, exclude_seen=user_seen.get(user_id, set()))

    print("[compare] Evaluating Popularity fallback...")
    return evaluate_model(recommend_fn, test_dict_raw, config.eval.k_values)


def evaluate_gru(dataset: dict, config: Config) -> Optional[dict]:
    model_path = config.path(config.artifacts.model_path)
    if not model_path.exists():
        print(f"[compare] No GRU checkpoint at {model_path} -- skipping GRU evaluation.")
        return None

    import torch

    from src.models.gru_model import GRURecommender

    id_maps = dataset["id_maps"]
    num_items = id_maps["num_items"]
    gru_cfg = config.gru

    model = GRURecommender(
        num_items=num_items,
        embed_dim=gru_cfg.embed_dim,
        hidden_dim=gru_cfg.hidden_dim,
        num_layers=gru_cfg.num_layers,
        dropout=gru_cfg.dropout,
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    max_k = max(config.eval.k_values)
    test_input_seqs = dataset["test_input_seqs"]

    def recommend_fn(user_idx):
        seq = test_input_seqs[user_idx]
        seq_t = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits = model(seq_t).squeeze(0)
        logits[0] = float("-inf")  # mask padding token
        seen = set(int(i) for i in seq if i != 0)
        for item_idx in seen:
            logits[item_idx] = float("-inf")
        top_k = torch.topk(logits, k=max_k).indices.tolist()
        return top_k

    print("[compare] Evaluating GRU sequential model...")
    return evaluate_model(recommend_fn, dataset["test_relevant"], config.eval.k_values)


def plot_comparison(results: dict, config: Config, out_path: Path) -> None:
    primary_k = config.eval.primary_k
    metric_keys = [f"precision@{primary_k}", f"recall@{primary_k}", f"hr@{primary_k}", f"ndcg@{primary_k}", "mrr"]
    models = [m for m in results if results[m] is not None]

    x = range(len(metric_keys))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for i, model_name in enumerate(models):
        values = [results[model_name].get(key, 0.0) for key in metric_keys]
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, values, width=width, label=model_name, color=colors[i % len(colors)])

    ax.set_xticks([xi + width * (len(models) - 1) / 2 for xi in x])
    ax.set_xticklabels(metric_keys, rotation=20)
    ax.set_ylabel("Score")
    ax.set_title(f"Model comparison @ k={primary_k}")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[compare] Saved comparison plot to {out_path}")


def main(config: Config | None = None) -> dict:
    config = config or load_config()
    set_all_seeds(config.seed)
    dataset = load_processed(config)

    results = {}
    results["svd"] = evaluate_svd(dataset, config)
    results["popularity"] = evaluate_popularity(dataset, config)
    gru_results = evaluate_gru(dataset, config)
    if gru_results is not None:
        results["gru"] = gru_results

    for model_name, metrics in results.items():
        print(f"\n[compare] === {model_name.upper()} ===")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

    results_path = config.path(config.artifacts.results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[compare] Wrote results to {results_path}")

    plot_comparison(results, config, config.path("plots") / "metric_comparison.png")
    return results


if __name__ == "__main__":
    main()
