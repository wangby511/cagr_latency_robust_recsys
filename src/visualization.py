"""Plotting utilities for experiment outputs."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_metrics(metrics_csv: str | Path, output_path: str | Path) -> None:
    """Create a compact bar chart of key partition metrics."""
    metrics = pd.read_csv(metrics_csv)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    display = metrics.set_index("method")[["edge_cut_ratio", "load_imbalance", "p95_latency_ms"]]
    ax = display.plot(kind="bar", figsize=(8, 4), rot=0)
    ax.set_title("Partitioning quality and simulated inference latency")
    ax.set_ylabel("Metric value")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
