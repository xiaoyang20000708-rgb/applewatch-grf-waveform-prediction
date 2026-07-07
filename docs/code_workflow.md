# Code workflow

| Manuscript methods item | Public script |
|---|---|
| Trial selection | `01_manifest_screening.py` |
| Signal alignment | `02_align_from_manifest.py` |
| Alignment QC | `03_alignment_qc.py` |
| 101-point 3D-GRF waveform construction | `04_build_grf3d_waveform_dataset.py` |
| Baseline models | `05_train_grf3d_baselines.py` |
| Activity-informed residual CNN | `06_train_grf3d_residual_cnn.py` |
| Fold-level metrics | `07_compute_fold_metrics.py` |
| Statistical reporting | `08_statistical_reporting.py` |
| Main tables | `09_generate_main_tables.py` |
