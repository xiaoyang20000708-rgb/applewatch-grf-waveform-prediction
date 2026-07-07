# Apple Watch IMU-based 3D-GRF waveform prediction

This repository contains the analysis code used for the manuscript:

**Prediction of Ground Reaction Force Waveforms Using Consumer-Grade Wearable Devices and a Convolutional Neural Network**

The public workflow reproduces the main analyses only. Exploratory vGRF-only scripts, tuning experiments, local debug checks, Chinese-language figures, and manuscript-formatting drafts were excluded.

## Data

The analysis uses the open-access multimodal biomechanics dataset released through Zenodo: `https://doi.org/10.5281/zenodo.17376717`.

Download the original dataset separately and edit `config.yaml` before running the code.

## Required external file

`02_align_from_manifest.py` expects the dataset authors' `alignment_pipeline.py` file. Place it at the path specified by `alignment_pipeline_path` in `config.yaml`.

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

```bash
cp config.yaml.template config.yaml
```

Then edit local paths in `config.yaml`.

## Run order

```bash
python scripts/01_manifest_screening.py --config config.yaml
python scripts/02_align_from_manifest.py --config config.yaml
python scripts/03_alignment_qc.py --config config.yaml
python scripts/04_build_grf3d_waveform_dataset.py --config config.yaml
python scripts/05_train_grf3d_baselines.py --config config.yaml
python scripts/06_train_grf3d_residual_cnn.py --config config.yaml
python scripts/07_compute_fold_metrics.py --config config.yaml
python scripts/08_statistical_reporting.py --config config.yaml
python scripts/09_generate_main_tables.py --config config.yaml
```

## Leakage control

The final CNN uses leave-one-subject-out cross-validation. In each fold, the test participant is fully held out. A validation participant is selected only from the remaining training participants for early stopping. Input standardization, activity-specific mean GRF waveforms, residual targets, and stance-duration normalization are computed from training participants only.

## Statistical reporting

`08_statistical_reporting.py` implements Fisher-z aggregation of Pearson r, 95% confidence intervals for key metrics, Friedman tests with Kendall's W, Wilcoxon signed-rank tests with rank-biserial correlation, and participant-level variability summaries.
