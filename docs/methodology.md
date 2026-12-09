# Experimental protocol

## Prediction contract

The source is an event relation with columns `event_id, actor, item, context, day, outcome, signal`. There is at most one event per actor/day. Given a participating actor at day `t`, predict that event's binary outcome. Participation and the actor identifier are assumed known. The event's other keys, its numeric signal, and its outcome are deliberately excluded from the inputs. The event ID is for evaluation alignment, not a feature.

For lookback `L`, use only `H_t = { e : t - L <= e.day < t }`. Dates are partitioned chronologically after a warmup period. Train labels are the only supervised fitting labels; the full validation split is used for neural checkpoint selection by log loss. Test predictions are made with frozen model weights. Earlier realized outcomes in the test interval may enter subsequent historical snapshots, as in a rolling operational evaluation. This assumes same-day outcomes become available before later prediction dates. No model predicts which actors will participate, and the protocol is not a cold-start actor-disjoint benchmark.

The historical data are sorted deterministically. Categorical IDs index nodes but are not learned embeddings. Features and edges are materialized separately at each cutoff. No normalization fitted on validation/test data is used. A same-day event's product, context and signal are not exposed even if known in some applications. This is intentionally conservative.

## Models

The tabular baseline receives 15 features. For each actor, compute log-count, mean outcome, mean signal, normalized recency and recent-half-window mean outcome. For the actor's historic items and contexts, pool the analogous historical entity statistics using event-frequency weights. Missing histories get neutral rate 0.5 and maximum age. Logistic regression and the multilayer perceptron use a scaler fitted only on selected train rows. Gradient boosting uses fixed shallow-tree settings.

Graph snapshots have four node types (`actor`, `item`, `context`, `event`) and six directed relation types (each historical event connected bidirectionally to its three associated entities). Entity nodes use their own five historical summary features. Event nodes encode the historical outcome, signal, normalized age and a mask indicator. Query-only actors are isolated roots.

The mean model is GraphSAGE-style heterogeneous message passing, implemented in PyTorch with `index_add` rather than depending on PyTorch Geometric compiled extensions:

```
h_v^(l+1) = ReLU(LayerNorm(W_self,type(v) h_v^l
                   + sum_r mean_{u in N_r(v)} W_r h_u^l))
```

The attention alternative weights transformed source messages with a relation-specific query projection of the destination, using a numerically stable destination-wise softmax. Both use two layers, 32 hidden dimensions, and a scalar actor readout in the reference experiment. They are not exact reproductions of published GraphSAGE or GAT algorithms.

Masked pretraining reconstructs a randomly masked 20% of historical event numeric signals on train snapshots, with the mask channel set. Entity summary inputs are zeroed during pretraining so aggregate features cannot trivially reveal the masked values. The auxiliary decoder is separate from the classification head. Pretraining uses historical event outcomes as inputs, not target query labels. After pretraining, optimize the same binary cross-entropy objective as the other graph models. This is a small auxiliary objective, not a pretrained foundation model.

## Comparisons

- Primary comparison: seven models, seeds 11/29/47; configurations are fixed, no test-set tuning or exhaustive hyperparameter optimization. Deterministic algorithms can produce identical scores across seeds.
- Label efficiency: nested seeded subsets of 5%, 10%, 25%, 50%, 100% of train query labels, seed 11. All methods retain full historical observations, including historical outcomes; this isolates *supervised label* budget, not total data scarcity. The full validation set remains available.
- Edge ablations: retrain the mean model after removing both directions of item or context relations. Other edges and features remain unchanged. No actor features contain pooled item/context statistics, so removed relations cannot leak through precomputed actor features. Item/context summaries of the remaining relation can still be correlated with the removed one.
- Timing: wall-clock fit (including model setup/checkpointing and pretraining if applicable), one pass over test predictions excluding feature construction; snapshot construction timed separately. These are not hardware-independent or serving latency measurements. Neural fits include preparation of graph tensors. No memory benchmark is claimed.

## Metrics and dependence

Area under the receiver operating characteristic curve (AUROC), average precision (AP), Brier score, binary log loss and 10-bin expected calibration error (ECE) are computed on identical held-out rows. The Brier score is mean `(p-y)^2`; ECE weights the absolute gap between mean predicted probability and observed frequency in each nonempty equal-width bin by its count. Calibration plots use the first seed. Model comparison charts show mean and standard deviation across seeds, not independent-sample confidence intervals.

For the preregistered mean-model-minus-XGBoost contrast, resample circular contiguous blocks of three test dates jointly across both models and all matched seeds. Within each resample, compute each seed's pooled AUROC difference and average across seeds. Report 2.5% and 97.5% empirical percentiles over 500 draws. With only 11 test dates and recurring actors, this is a descriptive sensitivity interval conditional on the generated panel and fitted models, not proof of statistical significance or an estimate of population generalization. Longer time series, multiple independent simulated panels, and actor-aware resampling are important extensions.

## Dataset scope

The bundled reference dataset is generated by a seeded simulator. Actor ability, persistent item preference, context effects, and drifting shared item effects determine outcome probabilities. No latent variable enters the returned feature table. It was designed to exercise the relational pipeline, not to favor a particular model or mimic a real business. The exact event table hash, configuration, software versions, and all held-out probabilities are persisted.

The optional F1 adapter consumes `results` and `races` from the Ergast-derived RelBench `rel-f1` tables (or compatible local CSVs), joining the race key to obtain date and circuit. It predicts top-three outcome (`positionOrder <= 3`) for a participating driver with only previous result rows and historical grid position as inputs. This is a custom task, not the official RelBench driver-top3 task or leaderboard protocol. Historic shared-drive/multiple-event records, missing keys and unexpected columns fail closed. Limit the initial real-data experiment to a modern date range. The full remote download was not possible in the reference execution environment; the adapter has fixture tests but has not been validated on the actual hosted data.

## References

- Fey et al. (2024), [Relational Deep Learning: Graph Representation Learning on Relational Databases](https://proceedings.mlr.press/v235/fey24a.html), ICML.
- Robinson et al. (2024), [RelBench: A Benchmark for Deep Learning on Relational Databases](https://arxiv.org/abs/2407.20060), NeurIPS Datasets and Benchmarks.
- Hamilton, Ying, Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216).
- Veličković et al. (2018), [Graph Attention Networks](https://arxiv.org/abs/1710.10903).
- [RelBench repository and dataset loader](https://github.com/stanford-star/relbench); [hosted tables and data terms](https://huggingface.co/datasets/stanford-star/relbench-v1).
