"""Preprocessing utilities for graph partitioning and inference simulation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_edges(data_dir: str | Path) -> pd.DataFrame:
    """Load interaction edges from a generated dataset directory."""
    path = Path(data_dir) / "interactions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing interactions file: {path}")
    edges = pd.read_csv(path)
    required = {"user_id", "item_id", "rating"}
    missing = required.difference(edges.columns)
    if missing:
        raise ValueError(f"interactions.csv is missing columns: {sorted(missing)}")
    return edges


def build_node_table(edges: pd.DataFrame) -> pd.DataFrame:
    """Build user/item node features used by partitioners."""
    user_degree = edges.groupby("user_id").size().rename("degree").reset_index()
    user_degree["node_type"] = "user"
    user_degree["node_id"] = "u" + user_degree["user_id"].astype(str)
    user_degree = user_degree[["node_id", "node_type", "degree"]]

    item_degree = edges.groupby("item_id").size().rename("degree").reset_index()
    item_degree["node_type"] = "item"
    item_degree["node_id"] = "i" + item_degree["item_id"].astype(str)
    item_degree = item_degree[["node_id", "node_type", "degree"]]

    nodes = pd.concat([user_degree, item_degree], ignore_index=True)
    nodes["degree"] = nodes["degree"].astype(int)
    return nodes.sort_values(["node_type", "degree"], ascending=[True, False]).reset_index(drop=True)


def edge_node_ids(edges: pd.DataFrame) -> pd.DataFrame:
    """Return an edge list with string node identifiers."""
    out = edges.copy()
    out["src"] = "u" + out["user_id"].astype(str)
    out["dst"] = "i" + out["item_id"].astype(str)
    return out[["src", "dst", "rating"]]


def train_test_split_edges(edges: pd.DataFrame, test_fraction: float = 0.2, seed: int = 13) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly split positive interactions into train and test edges."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(edges)) < test_fraction
    return edges.loc[~mask].reset_index(drop=True), edges.loc[mask].reset_index(drop=True)
