# Limitations

- The dataset is synthetic and cannot represent the full complexity of real recommender serving workloads.
- The latency model is analytical and simplified. It does not measure real GPU, CPU, or accelerator behavior.
- The improved partitioner is a heuristic, not an optimal graph partitioning algorithm.
- The prototype does not train a deep recommender model. Recommendation quality is represented only by a simple popularity reference metric.
- The method assumes static graph structure during one experiment run and does not model traffic drift.
- Communication cost is represented by a constant penalty, while real systems may have heterogeneous links, memory hierarchies, and contention.
- Results should be interpreted as evidence that the implementation is reproducible and technically meaningful, not as a production benchmark.

# Future work

- Calibrate the latency model using traces from actual heterogeneous devices.
- Compare with established graph partitioning libraries or multi-objective optimization methods.
- Add dynamic request batching and time-varying item popularity.
- Evaluate on a small public recommender dataset.
- Extend the model to distinguish embedding lookup, message passing, and ranking-stage costs.
