# CAGR Latency-Robust Recommender Graph Partitioning

A lightweight research prototype for studying communication-aware graph partitioning in recommender-system inference workloads.

This repository is a laptop-runnable prototype, not a production recommender system. It uses synthetic user-item interaction data to compare a simple hash partitioning baseline against a communication-aware greedy partitioning method for simulated cross-accelerator inference.

## Project overview

Large recommender models often depend on graph-like relationships between users and items. During inference, user-item messages or embedding lookups can become expensive when graph nodes are split across devices and intermediate messages must cross device boundaries. This prototype studies a narrow systems question: can a simple graph-aware partitioner reduce cross-device communication without causing severe device-load imbalance?

The project generates a skewed synthetic user-item graph, builds graph features, partitions nodes across simulated devices, and evaluates partition quality through edge cuts, load imbalance, and a simple latency model.

## Research problem

**Narrow problem:** Given a synthetic bipartite recommender inference graph, assign user and item nodes to a small number of simulated accelerator devices so that cross-device user-item edges are reduced while keeping the workload reasonably balanced.

The baseline method is stable hash partitioning. The improved method is a communication-aware greedy partitioner that places high-degree nodes first and prefers devices that already contain many neighboring nodes, while applying a load penalty to avoid concentrating all work on one device.

## Why the topic matters

Recommender inference is sensitive to both computation and data movement. Even when a model is accurate, serving-time performance can degrade if graph messages or embeddings frequently move across devices. A small, reproducible prototype helps isolate one technical mechanism: graph partition quality as a driver of communication cost.

## Repository structure

```text
cagr_latency_robust_recsys/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

Generated data and outputs are created at runtime under `data/synthetic/` and `outputs/`.

## Installation

```bash
cd cagr_latency_robust_recsys
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate a synthetic bipartite user-item graph with skewed item popularity and user segments.
2. Build node-level features, especially degree, from the training interaction graph.
3. Partition nodes across four simulated accelerator devices.
4. Compare:
   - `hash_baseline`: stable hash assignment by node identifier.
   - `communication_aware_greedy`: high-degree-first greedy assignment using neighbor co-location and load penalty.
5. Evaluate with:
   - `edge_cut_ratio`: fraction of user-item edges crossing devices.
   - `load_imbalance`: maximum device degree load divided by average degree load.
   - `mean_latency_ms` and `p95_latency_ms`: simulated batch inference latency based on compute and cross-device communication costs.
   - `popularity_auc_reference`: a small recommendation sanity check, not the main systems metric.

## Example output

A typical run prints a metrics table similar to:

```text
Experiment completed. Key metrics:
                    method  edge_cut_ratio  load_imbalance  mean_latency_ms  p95_latency_ms  popularity_auc_reference
             hash_baseline        0.74...          1.0...           ...             ...                    ...
communication_aware_greedy        0.3...           1.1...           ...             ...                    ...
```

Exact values can vary slightly with environment and dependency versions, but the random seed is fixed in the experiment configuration.

The run writes:

```text
outputs/metrics.csv
outputs/metrics.png
outputs/partition_hash_baseline.csv
outputs/partition_communication_aware.csv
outputs/device_summary_improved.csv
```

## Limitations

This prototype uses synthetic data, a simplified latency model, and a lightweight heuristic. It does not execute on real accelerators, does not train a neural recommender, and does not claim deployment-level performance. The goal is to provide a clear, reproducible implementation of one research idea.

## Future work

Future extensions could replace the synthetic graph with public recommender data, add richer latency calibration from hardware traces, compare against established graph partitioners, and evaluate dynamic batching or changing traffic distributions.

## Disclaimer

This repository is a research prototype intended for reproducible experimentation and technical demonstration. It is not an industry-ready recommender serving system and should not be interpreted as evidence of production adoption or real-world performance guarantees.
