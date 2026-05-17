"""Run the complete reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import SyntheticConfig, save_dataset
from src.preprocessing import load_edges, build_node_table, edge_node_ids, train_test_split_edges
from src.baseline import hash_partition
from src.model import communication_aware_partition, device_summary
from src.evaluation import evaluate_partition, popularity_auc
from src.visualization import plot_metrics


def main() -> None:
    data_dir = ROOT / "data" / "synthetic"
    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = SyntheticConfig()
    save_dataset(data_dir, config)

    edges = load_edges(data_dir)
    train_edges, test_edges = train_test_split_edges(edges, seed=config.seed)
    nodes = build_node_table(train_edges)
    edge_nodes = edge_node_ids(train_edges)

    baseline = hash_partition(nodes, n_devices=4)
    improved = communication_aware_partition(nodes, edge_nodes, n_devices=4, balance_weight=0.65)

    metrics = pd.DataFrame([
        evaluate_partition("hash_baseline", edge_nodes, baseline),
        evaluate_partition("communication_aware_greedy", edge_nodes, improved),
    ])
    auc = popularity_auc(train_edges, test_edges, n_items=config.n_items, seed=config.seed)
    metrics["popularity_auc_reference"] = auc

    metrics.to_csv(output_dir / "metrics.csv", index=False)
    baseline.to_csv(output_dir / "partition_hash_baseline.csv", index=False)
    improved.to_csv(output_dir / "partition_communication_aware.csv", index=False)
    device_summary(improved).to_csv(output_dir / "device_summary_improved.csv", index=False)
    plot_metrics(output_dir / "metrics.csv", output_dir / "metrics.png")

    print("Experiment completed. Key metrics:")
    print(metrics.to_string(index=False))
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()
