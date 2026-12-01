# UnifiedRig V0.6: Training reference

This reference covers the experimental UnifiedRig V0.6 implementation. WholeBody V2 uses a separate research architecture. Training requires separately authorized local assets, an appropriate extracted dataset and compatible checkpoints, none of which are distributed here.

## Running an experiment

Use an existing Python environment with PyTorch and the dependencies required by the training scripts. Avoid concurrent training runs that compete for the same GPU or checkpoint directory.

Inspect the available options:

```powershell
.\.venv\Scripts\python.exe training/train_unified_rig.py --help
```

A bounded CUDA experiment using the default local inputs:

```powershell
.\.venv\Scripts\python.exe training/train_unified_rig.py --device cuda --pose-batch auto --steps 2000 --eval-every 200 --confirm-authorized
```

Only use the authorization flag if all required permissions have been verified. The optional external teacher adapter requires its own local installation and authorization; consult the CLI options if using it.

The legacy dashboard can be opened separately:

```powershell
.\.venv\Scripts\python.exe minto_dashboard_v5.py
```

To resume a compatible experiment, retain its original dataset and teacher configuration:

```powershell
.\.venv\Scripts\python.exe training/train_unified_rig.py --device cuda --resume --confirm-authorized
```

Use a bounded step budget for initial experiments. The dashboard monitors training but does not control it.

## Research design

The trainer combines compatible visual and graph encoders, synthetic geometry supervision, teacher-guided learning, and replay of difficult training examples. Teacher predictions are used selectively where they outperform the student. Evaluation poses are excluded from replay.

The parameterized geometry library supports affine transformations, predicted rotation centers, thin-plate splines and learned residuals. Optional external teacher predictions are experimental candidate supervision, not ground truth.

Checkpoint acceptance uses real-rig evaluation and regression checks. Improvements on synthetic data do not compensate for regressions on real rigs. Family-aware splits are intended to reduce leakage; inherited checkpoints may retain prior exposure.

## Runtime and outputs

CUDA pose batching and input caching reduce redundant work. Auto-batching measures throughput and available memory rather than targeting maximum utilization. Legacy V0.6 defaults to float64; this does not recover precision lost in float32 source data.

The trainer records latest and accepted checkpoints, evaluation metrics and experimental history locally. Keep these outputs out of public commits unless separately reviewed and authorized.

## Limitations

Synthetic CPU tests covered compatible weight transfer, differentiable geometric rules, checkpoint resume and dashboard rendering. They do not establish production rigging quality. Landmark detection, learned hierarchy, clipping, opacity, physics and native editable project export are not complete in this legacy trainer.

For recent experimental results, see [WholeBody V2 research](research/2026-11-29-wholebody-v2.md).
