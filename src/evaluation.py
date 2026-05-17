"""Evaluation metrics for partition quality and simulated inference latency."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def edge_cut_ratio(edge_nodes: pd.DataFrame, partition: pd.DataFrame) -> float:
    """Fraction of edges whose endpoints are placed on different devices."""
    device = partition.set_index("node_id")["device"].to_dict()
    cuts = [device[row.src] != device[row.dst] for row in edge_nodes.itertuples(index=False)]
    return float(np.mean(cuts)) if cuts else 0.0


def load_imbalance(partition: pd.DataFrame) -> float:
    """Max device degree load divided by average degree load."""
    loads = partition.groupby("device")["degree"].sum().to_numpy(dtype=float)
    if len(loads) == 0 or loads.mean() == 0:
        return 0.0
    return float(loads.max() / loads.mean())


def simulate_latency_ms(
    edge_nodes: pd.DataFrame,
    partition: pd.DataFrame,
    compute_ms_per_edge: float = 0.003,
    cross_device_ms: float = 0.018,
    batch_size: int = 256,
) -> dict[str, float]:
    """Estimate inference latency for batches of user-item messages.

    The model is intentionally simple: every edge has a compute cost, and every
    cross-device edge adds a communication cost. Batches emulate serving-time
    mini-batches for recommender inference.
    """
    device = partition.set_index("node_id")["device"].to_dict()
    costs = []
    for start in range(0, len(edge_nodes), batch_size):
        batch = edge_nodes.iloc[start:start + batch_size]
        cross = sum(device[row.src] != device[row.dst] for row in batch.itertuples(index=False))
        cost = len(batch) * compute_ms_per_edge + cross * cross_device_ms
        costs.append(cost)
    if not costs:
        return {"mean_latency_ms": 0.0, "p95_latency_ms": 0.0}
    return {
        "mean_latency_ms": float(np.mean(costs)),
        "p95_latency_ms": float(np.percentile(costs, 95)),
    }


def popularity_auc(train_edges: pd.DataFrame, test_edges: pd.DataFrame, n_items: int, seed: int = 13) -> float:
    """Compute a small recommendation sanity metric using item popularity scores.

    This metric is not the main contribution. It checks that the synthetic graph
    supports a standard recommendation signal while partitioning is evaluated
    separately through systems-oriented metrics.
    """
    rng = np.random.default_rng(seed)
    popularity = train_edges.groupby("item_id").size().reindex(range(n_items), fill_value=0).to_numpy(dtype=float)
    popularity = np.log1p(popularity)

    positives = test_edges[["user_id", "item_id"]].drop_duplicates()
    neg_item_ids = rng.integers(0, n_items, size=len(positives))
    labels = np.r_[np.ones(len(positives)), np.zeros(len(positives))]
    scores = np.r_[popularity[positives["item_id"].to_numpy()], popularity[neg_item_ids]]
    return float(roc_auc_score(labels, scores))


def evaluate_partition(name: str, edge_nodes: pd.DataFrame, partition: pd.DataFrame) -> dict[str, float | str]:
    """Return all partition-focused metrics for a method."""
    latency = simulate_latency_ms(edge_nodes, partition)
    return {
        "method": name,
        "edge_cut_ratio": edge_cut_ratio(edge_nodes, partition),
        "load_imbalance": load_imbalance(partition),
        **latency,
    }
