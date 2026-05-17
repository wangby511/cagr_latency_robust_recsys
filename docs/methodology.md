# Methodology

## Objective

The prototype studies whether a lightweight graph-aware partitioning method can reduce simulated cross-device communication for recommender-system inference graphs.

## Data generation

The experiment creates a synthetic bipartite graph with users and items. Users are assigned to latent segments, and each segment has stronger affinity for a subset of items. Item popularity follows a skewed distribution so that a small number of items receive many interactions, reflecting a common recommender workload pattern.

The generated files are:

- `users.csv`: user identifiers and segment IDs.
- `items.csv`: item identifiers and synthetic popularity ranks.
- `interactions.csv`: positive user-item interactions with timestamps and ratings.

## Preprocessing

The preprocessing stage converts interaction rows into a graph edge list:

- User nodes are represented as `u<id>`.
- Item nodes are represented as `i<id>`.
- Node degree is used as a simple proxy for workload intensity.

The interaction graph is split into train and test edges. Partitioning uses the train graph only.

## Baseline method

The baseline assigns each node to a simulated device by stable MD5 hash of the node identifier. This baseline is easy to reproduce and generally distributes node counts, but it ignores graph structure.

## Improved method

The improved method is a communication-aware greedy partitioner:

1. Sort nodes by descending degree.
2. For each node, score every device.
3. Reward a device when it already contains many assigned neighbors of the current node.
4. Penalize a device when its cumulative degree load is above the target average.
5. Assign the node to the device with the highest score.

This heuristic is intentionally simple enough to inspect and run quickly, while still expressing the main research idea: reduce communication by co-locating connected graph nodes.

## Evaluation metrics

### Edge cut ratio

The edge cut ratio is the fraction of user-item edges whose endpoints are assigned to different devices. Lower is better.

### Load imbalance

Load imbalance is the maximum device degree load divided by average device degree load. A value close to 1 indicates better balance.

### Simulated latency

The latency model assigns each edge a small compute cost and each cross-device edge an additional communication cost. Edges are grouped into serving-style batches, and the experiment reports mean and p95 batch latency.

### Popularity AUC reference

The repository includes a small popularity-based AUC metric to verify that the synthetic dataset contains a basic recommendation signal. This metric is not used to claim that the partitioning method improves model accuracy.

## Reproducibility

The experiment uses fixed random seeds and writes all output files to `outputs/`. Running `python experiments/run_experiment.py` regenerates the dataset and metrics from scratch.
