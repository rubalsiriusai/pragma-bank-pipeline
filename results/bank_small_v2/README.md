# Results: `bank_small_v2`

Fresh pretraining of the **small** pragmatiq model (dim 192, about 10M parameters) on the bank event data. This was followed by frozen-embedding probes on three label tasks.

## Training

| | |
|---|---|
| Hardware | 1× NVIDIA A10G (24 GB), 4 CPU cores |
| Data | 9,585 customers, 29.8M events → 281,012,230 tokens |
| Schedule | 2,859 steps = **2 epochs**, 196,608 tokens per step, no gradient accumulation |
| Config | [`configs/pretrain_small_2epoch.yaml`](../../configs/pretrain_small_2epoch.yaml) |
| Throughput | ≈ 374k tokens/s, ≈ 16 GB GPU memory |
| Loss | 8.23 at step 1 → 1.70 at step 2,850 (masked-token accuracy 0.81) |

The batch size was chosen by measuring GPU use on short test runs:

| Tokens per step | GPU-Util | Peak GPU memory | Throughput |
|---|---|---|---|
| 65,536 | 57% | 5.6 GB | 303k tok/s |
| 98,304 | 63% | 8.4 GB | 349k tok/s |
| 196,608 (used) | 79% | 16 GB | 393k tok/s |

Before training, the pipeline checked the data. Events and profiles matched the raw tables on all 24 checks. The tokenized shards passed validation with 52 PASS, 0 FAIL and 3 SKIPPED; the 3 skipped checks needed an output path that wasn't set. See [`validation/`](validation/).

## Probe results

A gradient-boosting classifier (`HistGradientBoostingClassifier`) is fit on the frozen customer embeddings, with a stratified 70/30 split. The **baseline** fits the same classifier on raw event counts only. Histories are cut at each label's evaluation date, so neither method sees the outcome window. *Balanced* reweights the classes by `n / (2 · n_class)` for both the model and the baseline.

| Task | Positive rate | Class weight | Model ROC-AUC | Baseline ROC-AUC | Model PR-AUC | Baseline PR-AUC |
|---|---|---|---|---|---|---|
| churn_6m | 0.8% | none | **0.910** | 0.877 | **0.092** | 0.066 |
| | | balanced | **0.895** | 0.843 | 0.081 | **0.086** |
| default_12m | 1.8% | none | 0.627 | **0.651** | **0.047** | 0.038 |
| | | balanced | 0.637 | **0.656** | **0.056** | 0.032 |
| fraud_12m | 6.1% | none | 0.548 | **0.584** | 0.070 | **0.074** |
| | | balanced | 0.558 | **0.561** | 0.067 | **0.073** |

A random classifier scores 0.5 ROC-AUC, and its PR-AUC equals the positive rate. Accuracy is omitted because predicting "no" for every customer already scores 94–99% on these tasks.

- **Churn:** the pretrained embeddings beat the raw-count baseline on ROC-AUC with either weighting.
- **Default:** a modest signal. The model leads on PR-AUC and trails slightly on ROC-AUC.
- **Fraud:** close to random for both the model and the baseline.
- **Class weighting** moves the metrics by only about ±0.01–0.02. The test sets hold only about 22 churners, 47 defaulters and 167 fraud cases, so that is within noise.

## Files

- `training/pipeline.log`: full log of `scripts/vm_train.sh` (validation → pretrain → embed → probe)
- `training/metrics.jsonl`: loss, accuracy and throughput every 10 steps
- `training/run.yaml`, `training/meta.json`: resolved config, hardware and library versions
- `probes/<task>__unweighted.json`, `probes/<task>__balanced.json`: probe outputs
- `validation/data_pipeline_validation_report.csv`: tokenized-shard checks

The model checkpoint, customer embeddings and data are **not** included because they contain customer-level bank data.

## Reproduce

```bash
RUN_NAME=bank_small_v2 PRETRAIN_CONFIG=configs/pretrain_small_2epoch.yaml \
  nohup bash scripts/vm_train.sh > outputs/vm_train_v2.log 2>&1 &

# balanced probe for one task
pragmatiq probe outputs/tok --run outputs/runs/bank_small_v2 \
  --label data/processed/labels/churn_6m.parquet --class-weight balanced
```
