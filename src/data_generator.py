"""Synthetic user-item graph generator for recommender inference experiments.

The generator intentionally creates skewed item popularity and user activity,
which is common in recommender workloads and important for partitioning studies.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    n_users: int = 1200
    n_items: int = 900
    avg_edges_per_user: int = 24
    n_segments: int = 4
    seed: int = 13


def _segment_preferences(n_segments: int, n_items: int, rng: np.random.Generator) -> np.ndarray:
    """Create segment-specific item affinity vectors."""
    base = rng.gamma(shape=1.2, scale=1.0, size=(n_segments, n_items))
    # Make each segment prefer a different contiguous band of items.
    band = max(1, n_items // n_segments)
    for s in range(n_segments):
        start = s * band
        end = min(n_items, start + band)
        base[s, start:end] *= 3.5
    popularity = 1.0 / np.sqrt(np.arange(1, n_items + 1))
    return base * popularity


def generate_synthetic_graph(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate users, items, and positive interaction edges.

    Returns:
        users: user_id and segment.
        items: item_id and synthetic popularity rank.
        edges: user_id, item_id, timestamp, rating.
    """
    rng = np.random.default_rng(config.seed)
    users = pd.DataFrame({
        "user_id": np.arange(config.n_users),
        "segment": rng.integers(0, config.n_segments, size=config.n_users),
    })
    items = pd.DataFrame({
        "item_id": np.arange(config.n_items),
        "popularity_rank": np.arange(1, config.n_items + 1),
    })

    prefs = _segment_preferences(config.n_segments, config.n_items, rng)
    rows: list[tuple[int, int, int, float]] = []
    for uid, seg in users[["user_id", "segment"]].itertuples(index=False):
        degree = max(3, int(rng.poisson(config.avg_edges_per_user)))
        probs = prefs[seg] / prefs[seg].sum()
        chosen = rng.choice(config.n_items, size=min(degree, config.n_items), replace=False, p=probs)
        for item_id in chosen:
            # Rating is a noisy proxy for engagement strength.
            rating = 3.0 + 2.0 * rng.random() + 0.2 * (seg == (item_id % config.n_segments))
            rows.append((int(uid), int(item_id), int(rng.integers(1, 100000)), float(min(5.0, rating))))
    edges = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "rating"])
    return users, items, edges


def save_dataset(output_dir: str | Path, config: SyntheticConfig) -> None:
    """Generate and write the dataset as CSV files."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    users, items, edges = generate_synthetic_graph(config)
    users.to_csv(output / "users.csv", index=False)
    items.to_csv(output / "items.csv", index=False)
    edges.to_csv(output / "interactions.csv", index=False)


if __name__ == "__main__":
    save_dataset(Path("data/synthetic"), SyntheticConfig())
