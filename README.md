# HiHGNet

**Integrating Hypergraph Spatial Aggregation and Hierarchical Temporal Modeling for Brain Functional Connectivity Classification**

[Model](hihgnet/model.py) · [Training](train.py) · [Ablation results](paper/table4.csv)

HiHGNet classifies subjects from preprocessed ROI fMRI time series. Within each overlapping time window, the model computes a Pearson functional connectivity matrix and reconstructs a sparse binary hypergraph via Lasso regression. A shared nonlinear projection layer compresses each ROI's connection profile, while two zero-initialized residual branches incorporate within-window hypergraph propagation and cross-window temporal context from coupled group-level and ROI-level GRUs. Window-averaged features are flattened in fixed atlas order for classification.

## Quick CPU check

From this directory, install dependencies and run the synthetic example and unit tests:

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

`demo.py` generates 20 synthetic subjects with 8 ROIs and runs 2 epochs on one fold to verify preprocessing, training, checkpoint selection, and inference without external data.

## Prepare cohort data

Provide one UTF-8 CSV manifest per cohort. Each row specifies a subject ID, binary label (`0` for healthy control, `1` for target group), and relative path to a whitespace-separated numeric text file of shape `frames × ROIs` without a header:

```csv
id,label,path
subject001,0,roi/subject001.txt
subject002,1,roi/subject002.txt
```

Stratified 10-fold cross-validation requires at least 10 subjects per class. Keep ROI column ordering consistent with the brain atlas used for the cohort. This repository contains code and archived summary tables only; it includes no neuroimaging scans, subject manifests, or trained checkpoints.

| Dataset argument | ROIs and atlas | Cohort size | Paradigm |
| --- | --- | --- | --- |
| `Cannabis` (`cannabis`) | 90, Stanford | 128 controls + 195 chronic users | Cue-reactivity task |
| `COBRE` (`cobre`) | 118, Harvard–Oxford | 72 controls + 60 patients | Resting-state, schizophrenia |

Exact reproduction of paper splits and metrics requires the identical preprocessed ROI time series, participant ordering, and software environment (archived GPU runs used PyTorch 1.13.1+cu117 and NumPy 1.22.4 on an NVIDIA RTX 4090; floating-point results may vary slightly across platforms and library versions).

## Training and evaluation

Use a fresh output directory (`--out`) for each run. CPU is used by default; pass `--device cuda` to train on GPU:

```bash
python train.py --dataset COBRE --manifest private/cobre.csv --out runs/check --fold 1 --epochs 2 --validation-only
python train.py --dataset COBRE --manifest private/cobre.csv --out runs/cobre_full --device cuda
python train.py --dataset Cannabis --manifest private/cannabis.csv --out runs/cannabis_no_hg --variant no_hypergraph --device cuda
```

Default training runs for 200 epochs per fold with batch size 32 and AdamW (`lr=0.001`, `weight_decay=0.0001`); pass `--seed <int>` to fix random initialization and training-time sampling:

- **Preprocessing:** Each scan is divided into 9 overlapping windows covering 75% of frames (`--windows 9 --ratio 0.75`), computing window-wise Pearson correlation matrices and Lasso hypergraphs (`--alpha 0.30`, retaining anchor ROIs and deduplicating identical hyperedges within each window). Rows undergo RMS normalization before zero-padding to width 512, and the buffer-wide scaling factor is computed exclusively on training-fold subjects.
- **Cross-validation:** Subjects are stratified into 10 folds, using 1 test fold, 1 adjacent validation fold, and 8 training folds per split. During training, subject-level column masking retains 90% of valid connectivity columns across all rows and windows of each subject.
- **Checkpoint selection:** In each fold, the earliest checkpoint achieving peak main-head validation accuracy across the 200 epochs is selected and evaluated once on the held-out test fold. Results (`ACC`, `BACC`, and `AUC`) are reported as fold arithmetic mean and sample standard deviation (in %).

## Ablation variants and archived summary

| Variant (`--variant`) | Active components | Cannabis ACC / AUC | COBRE ACC / AUC |
| --- | --- | --- | --- |
| `full` | Trunk, hypergraph residual, coupled GRUs, both auxiliary heads | 79.29 / 84.97 | 71.32 / 79.55 |
| `no_hypergraph` | Trunk, coupled GRUs, temporal auxiliary head | 76.79 / 81.74 | 69.78 / 77.86 |
| `no_recurrence` | Trunk, hypergraph residual, per-window zero-state GRUs, spatial auxiliary head | 75.86 / 83.60 | 69.78 / 74.55 |
| `backbone` | Shared compressed trunk and ROI-ordered MLP readout | 74.00 / 82.09 | 65.93 / 76.93 |

Full mean and fold standard deviation figures are listed in [paper/table4.csv](paper/table4.csv). For single-factor validation sensitivity scans, vary one of `--windows`, `--ratio`, `--alpha`, `--groups`, `--hidden`, or `--fusion` together with `--validation-only`.

## Connection attribution (`--explain`)

Pass `--explain` to `train.py` to compute Integrated Gradients (IG) attributions on validation subjects for each fold's selected checkpoint. Holding each subject's per-window hypergraphs and diagonal entries fixed, symmetric off-diagonal FC entries are interpolated synchronously from the training-fold window-wise mean FC baseline while differentiating through row-wise RMS normalization (32 trapezoidal steps, automatically retrying with 64 steps if the completeness residual exceeds `0.001 + 0.01 × |margin change|`).

Per-subject arrays have shape `[windows, num_undirected_edges]` in upper-triangle row-major order. Fold summaries (`foldXX_ig.json`) record predicted-class logit-margin drop curves under IG-ranked edge replacement versus 20 random edge orderings. A full 10-fold run also outputs `attribution.json` containing normalized ROI and window attribution shares and descriptive target-minus-control Fisher-z differences (`delta_z`) on the top 50 attributed connections (0-based ROI indices).
