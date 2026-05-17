"""Communication-aware greedy partitioning for recommender inference graphs."""
from __future__ import annotations

from collections import defaultdict
import pandas as pd


def communication_aware_partition(
    nodes: pd.DataFrame,
    edge_nodes: pd.DataFrame,
    n_devices: int = 4,
    balance_weight: float = 0.65,
) -> pd.DataFrame:
    """Greedily assign nodes to reduce cross-device edges while limiting imbalance.

    The algorithm orders high-degree nodes first. Each node is assigned to the
    device that already contains the largest number of its neighbors, with a
    penalty for overloaded devices. This is not a full graph partitioner; it is
    deliberately lightweight and reproducible for laptop experiments.
    """
    if n_devices < 1:
        raise ValueError("n_devices must be positive")
    if not 0 <= balance_weight <= 5:
        raise ValueError("balance_weight should be in a practical range [0, 5]")

    neighbors: dict[str, set[str]] = defaultdict(set)
    for src, dst in edge_nodes[["src", "dst"]].itertuples(index=False):
        neighbors[src].add(dst)
        neighbors[dst].add(src)

    ordered = nodes.sort_values("degree", ascending=False).reset_index(drop=True)
    total_degree = {d: 0.0 for d in range(n_devices)}
    assignment: dict[str, int] = {}
    target_load = max(1.0, float(nodes["degree"].sum()) / n_devices)

    for node_id, _node_type, degree in ordered[["node_id", "node_type", "degree"]].itertuples(index=False):
        best_device = 0
        best_score = float("-inf")
        for device in range(n_devices):
            colocated_neighbors = sum(1 for nbr in neighbors[node_id] if assignment.get(nbr) == device)
            overload_penalty = balance_weight * (total_degree[device] / target_load)
            score = colocated_neighbors - overload_penalty
            if score > best_score:
                best_score = score
                best_device = device
        assignment[node_id] = best_device
        total_degree[best_device] += float(degree)

    out = nodes.copy()
    out["device"] = out["node_id"].map(assignment)
    return out[["node_id", "node_type", "degree", "device"]]


def device_summary(partition: pd.DataFrame) -> pd.DataFrame:
    """Summarize device load by node count and degree load."""
    return (
        partition.groupby("device")
        .agg(nodes=("node_id", "count"), degree_load=("degree", "sum"))
        .reset_index()
        .sort_values("device")
    )
