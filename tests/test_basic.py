from src.data_generator import SyntheticConfig, generate_synthetic_graph
from src.preprocessing import build_node_table, edge_node_ids
from src.baseline import hash_partition
from src.model import communication_aware_partition
from src.evaluation import edge_cut_ratio, load_imbalance


def test_partition_metrics_are_valid():
    users, items, edges = generate_synthetic_graph(SyntheticConfig(n_users=80, n_items=60, avg_edges_per_user=8, seed=7))
    nodes = build_node_table(edges)
    edge_nodes = edge_node_ids(edges)

    baseline = hash_partition(nodes, n_devices=3)
    improved = communication_aware_partition(nodes, edge_nodes, n_devices=3)

    for partition in [baseline, improved]:
        assert len(partition) == len(nodes)
        assert partition["device"].between(0, 2).all()
        assert 0.0 <= edge_cut_ratio(edge_nodes, partition) <= 1.0
        assert load_imbalance(partition) >= 1.0
