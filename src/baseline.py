"""Baseline partitioning methods."""
from __future__ import annotations

import hashlib
import pandas as pd


def hash_partition(nodes: pd.DataFrame, n_devices: int = 4) -> pd.DataFrame:
    """Assign each graph node to a device by a stable hash.

    This is a simple baseline: it tends to balance node counts but ignores graph
    connectivity, so many user-item edges may cross device boundaries.
    """
    if n_devices < 1:
        raise ValueError("n_devices must be positive")
    out = nodes.copy()
    def assign(node_id: str) -> int:
        digest = hashlib.md5(node_id.encode("utf-8")).hexdigest()
        return int(digest, 16) % n_devices
    out["device"] = out["node_id"].map(assign)
    return out[["node_id", "node_type", "degree", "device"]]
