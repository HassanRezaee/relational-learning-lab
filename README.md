# Relational Learning Lab

A controlled comparison of feature-engineered tabular models and heterogeneous graph neural networks for prediction from time-stamped relational data.

The question is not whether a graph neural network can learn from relational data. It is whether the improvement over a well-designed statistical baseline justifies the additional model and computational complexity.

![Temporal learning architecture](docs/architecture.svg)

## Reference experiment

The executable offline reference uses a simulated relational panel with 6,006 observed events, 128 actors, 32 items, eight contexts and drifting shared effects. At each date, predict a participating actor's binary outcome using the preceding 56 days of history. No current-event relationship or attribute is used. The test set contains 1,100 actor-event labels across 11 later dates.

The benchmark executes 43 distinct fits: seven primary models and two edge ablations across three matched seeds, plus nested supervised-label subsampling. Results below are measured, not illustrative. **They are synthetic-data results, not an official RelBench score or evidence of real-world superiority.**

| Model | AUROC (mean ± SD) | Avg. precision | Brier score | Mean fit time (s) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.6539 ± 0.0000 | 0.6982 | 0.2302 | 0.006 |
| XGBoost | 0.5982 ± 0.0056 | 0.6403 | 0.2457 | 0.101 |
| LightGBM | 0.6041 ± 0.0000 | 0.6434 | 0.2456 | 0.094 |
| Tabular MLP | 0.6464 ± 0.0024 | 0.6883 | 0.2318 | 0.087 |
| Relational mean (GraphSAGE-style) | 0.6492 ± 0.0014 | 0.6825 | 0.2325 | 1.324 |
| Relational attention | 0.6489 ± 0.0029 | 0.6847 | 0.2325 | 2.247 |
| Masked pretraining + mean | 0.6491 ± 0.0003 | 0.6839 | 0.2311 | 1.618 |

![Reference discrimination results](reports/reference/performance.svg)

Logistic regression achieved the highest AUROC and lowest Brier score in this configuration. The mean graph model exceeded XGBoost by 0.0511 AUROC (paired three-date block-bootstrap percentile interval: [0.0363, 0.0646]). Attention and masked pretraining did not improve mean AUROC materially over ordinary mean aggregation. Removing either item or context edges had little effect on this small panel. These are conditional findings from one simulation and a fixed model configuration, not universal model rankings. The bootstrap interval is descriptive given the short test sequence and repeated actors.

| Label efficiency | Relationship ablation |
|---|---|
| ![Held-out label efficiency](reports/reference/learning_curves.svg) | ![Paired edge ablation](reports/reference/ablation.svg) |
| **Calibration** | **Fit cost vs. discrimination** |
| ![Reliability curves](reports/reference/calibration.svg) | ![Accuracy and training compute](reports/reference/compute_tradeoff.svg) |

The [experiment report](reports/reference/report.html) is a standalone HTML file: download it and open it locally to see the complete analysis. [Metrics](reports/reference/metrics.csv), [predictions](reports/reference/predictions.csv.gz), and [provenance](reports/reference/summary.json) are retained, including seeds, timing, data hash, and software versions. The full experiment takes about 38 seconds on the reference Linux CPU environment, excluding plotting; timing on other systems will vary.

## Run locally

Python 3.10 or newer; Python 3.11–3.12 recommended. No API key or dataset download is needed for the synthetic benchmark after installing dependencies. The reference execution used Python 3.13.5 and CPU PyTorch 2.10.0. Other compatible package versions may change the numerical results.

From the **root of this repository**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# Regression tests and a small full-pipeline experiment
python -m pytest -q
relational-lab run --config configs/smoke.json --out reports/smoke

# Reference benchmark: seven models, three seeds, curves and ablations
relational-lab run --config configs/reference.json --out reports/local

# Regenerate figures from the saved outputs without retraining
relational-lab report --run reports/local
```

Open `reports/local/report.html` in a browser. On macOS: `open reports/local/report.html`. Each run requires a fresh output directory; completed runs are not silently overwritten. The CLI defaults to CPU; CUDA is optional (`--device cuda`, not verified in the reference execution). Tabular models remain on CPU. The implementation avoids PyTorch Geometric compiled extensions and uses PyTorch tensor operations directly.

### Real data: Formula 1 source tables

The real-data path accepts the `results` and `races` tables from [RelBench rel-f1](https://huggingface.co/datasets/stanford-star/relbench-v1) or schema-compatible local CSVs. The custom task is top-three finishing-order prediction, conditional on driver participation, based only on previous races. This is **not the official RelBench task or split**. The adapter is tested on a small fixture; downloading and running the actual hosted database was not possible in the reference environment.

```bash
python -m pip install -e '.[real]'
relational-lab download-f1 --revision main --out data/f1
relational-lab run --dataset f1 --data-dir data/f1 \
  --start 2000-01-01 --end 2024-01-01 \
  --validation-date 2014-01-01 --test-date 2019-01-01 \
  --lookback-days 365 --config configs/reference.json --out reports/f1
```

For a version-controlled result, replace `main` with a full dataset commit SHA. The run records SHA-256 hashes of the two input files. The adapter joins by `raceId`; validates source keys, dates, outcomes, and one event per actor/day; and fails rather than silently resolving ambiguous records. The proposed modern date interval avoids many historical shared-drive cases, but still needs validation against the actual files. See `docs/methodology.md` for the task contract. Source tables and real-data output are not included in the repository; respect upstream dataset terms before distributing them.

## Experimental controls

For each prediction cutoff `t`, use historical events in `[t - lookback, t)`. Construct both aggregate features and graph edges from this slice. Neither model family sees the target event's item, context, numeric signal or outcome. Train/validation/test are chronological, with no model fitting on the test labels. Earlier realized outcomes may enter later rolling histories. The full validation split is available for neural checkpoint selection.

The tabular baselines use 15 features: actor summaries and event-weighted summaries of historical item and context neighbors. The graph models use four node types and six directed relation types. Two layers of relation-specific mean aggregation or destination attention feed an actor-level binary classifier. Masked-signal pretraining reconstructs historical event attributes with entity summaries zeroed to prevent aggregate shortcuts. It is an auxiliary self-supervised objective, not a foundation model.

Label-efficiency experiments remove supervised training labels only, not historical observations. The curve uses one seed. Ablation models are retrained with both directions of the selected relation removed. Metrics include AUROC, average precision, Brier score, binary log loss, expected calibration error, fit time, and full-test forward-pass time. Feature construction is timed separately. See [methodology](docs/methodology.md) for assumptions and the paired block-resampling estimand.

## Code layout

```text
src/relational_lab/
  data.py         synthetic generator, schema validation, F1 adapter
  temporal.py     chronological splits, graph snapshots, tabular features
  models.py       typed mean/attention layers, auxiliary decoder, MLP
  train.py        baseline fitting, masked pretraining, checkpoint selection
  metrics.py      discrimination, calibration, temporal block bootstrap
  experiment.py   configuration-driven runner, predictions and provenance
  report.py       result-driven SVG figures and standalone HTML
  cli.py          run, download-f1 and report commands
configs/          reference and quick smoke experiment configurations
tests/            data contracts, leakage, ablations, metrics, model fitting
reports/reference/ measured reference artifacts
docs/             architecture, methodology and validation notes
.github/workflows/ci.yml
```

## Validation and limitations

Tests mutate same-day and future records, check graph-edge invariants, verify isolated cold-start roots, ensure nested label subsets, check both ablation directions, test attention normalization and masked pretraining, exercise every model, and verify a complete report generation run. The real F1 adapter is fixture-tested only. GitHub Actions is configured for a CPU test and offline smoke experiment; hosted CI and CUDA have not been executed in this environment.

The reference uses small full-snapshot graphs, fixed model configurations and a single simulated panel. No claim is made about scalability to large relational databases, memory efficiency, foundation-model pretraining, or official RelBench leaderboard performance. A real-data run with stronger tuned baselines and longer temporal evaluation is the next scientific milestone.

## References

- Fey et al., [Relational Deep Learning: Graph Representation Learning on Relational Databases](https://proceedings.mlr.press/v235/fey24a.html), ICML 2024.
- Robinson et al., [RelBench: A Benchmark for Deep Learning on Relational Databases](https://arxiv.org/abs/2407.20060), NeurIPS 2024.
- Hamilton et al., [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216), NeurIPS 2017.
- Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903), ICLR 2018.

Code: MIT. External datasets retain their source licenses. See [LICENSE](LICENSE).
