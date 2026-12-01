# MintoAI AutoRig

MintoAI AutoRig is an open-source research project for automated 2D character rigging, combining supervised mesh deformation, computational geometry and neural networks.

## Research objectives

- Learn transferable motion and deformation from authorized rig data.
- Model spatial relationships across an entire character.
- Predict rig parameters for unfamiliar layered artwork.
- Develop executable rig exports and interactive quality inspection.
- Support local GPU training and reproducible evaluation.

## Source tree

- `training/`: experimental trainers, geometry rules and evaluation tools.
- `extractor/`: local rig-data extraction and validation tools.
- `research/`: public research results.
- [Legacy training guide](TRAINING_GUIDE_V06.md): instructions for the older UnifiedRig implementation.
- [Changelog](CHANGELOG.md): development history.

## Published research and development status

[WholeBody V2 research update](research/2026-11-29-wholebody-v2.md) documents the experimental 11.16-million-parameter architecture and initial training results. The public repository currently includes earlier research implementations; the V2 report does not imply that all V2 code or checkpoints have been released.

Production-quality autonomous rigging, learned hierarchy and multi-parameter interactions remain research goals.

## Data and licensing

Only use data and SDKs with appropriate authorization. Private assets, extracted datasets, permissions, credentials, SDK binaries and model weights are not distributed here.

MintoAI code is licensed under [AGPL-3.0](LICENSE), subject to applicable third-party notices. MintoAI is not affiliated with Live2D Inc.
