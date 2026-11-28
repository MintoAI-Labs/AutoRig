# Research update: Whole-body rig learning (V2)

Date: 2026-11-29

## Status

Experimental research only. No production checkpoint promotion or claim of complete autonomous rigging.

V2 extends the 5,357,998-parameter shared-binding network to 11,156,192 trainable parameters. The additional modules use drawable-level spatial attention, relative geometry and a direct displacement residual. The initialization preserves inherited predictions in synthetic equivalence tests. A local CUDA smoke run completed 500 optimizer updates, from inherited step 60,000 to 60,500.

## Earlier controlled loss trials

Four branches started from the same 5M checkpoint and used identical sampling schedules and 2,000 updates each.

| Objective | Moving RMS | Static RMS | Max error |
| --- | ---: | ---: | ---: |
| Output MSE | 0.6384 | 0.1382 | 15.0419 |
| Region-balanced | 0.5918 | 0.2021 | 18.2376 |
| Region-balanced + binding supervision | 0.6880 | 0.2956 | 19.0411 |
| Additional amplitude supervision | 0.6836 | 0.3187 | 18.7866 |

None passed the predefined continuation criteria. In the preceding 71k experiment, moving regions contributed approximately 84–99% of practice output MSE depending on control. Sparse moving regions alone therefore do not demonstrate that static vertices dominate the objective. Some held-out facial motions had negative raw displacement cosine similarity, indicating a direction/shape problem in addition to amplitude loss. These observations motivate direct vector prediction and spatial context, not simply stronger amplitude supervision.

## Whole-body V2 smoke run

The objective combines geometry error with direction, magnitude, inter-drawable motion relation and intra-mesh shape terms. The weights are experimental. The evaluation includes seven controls rather than the six of the earlier 5M comparison, so the two tables are not directly comparable.

| Development exam metric | Inherited baseline | After 500 updates |
| --- | ---: | ---: |
| Mean per-pair RMS | 0.44957 | 0.37158 |
| Moving RMS | 0.83212 | 0.70245 |
| Static RMS | 0.23328 | 0.17946 |
| Relation RMS | 0.49697 | 0.42635 |
| Shape RMS | 0.13184 | 0.11924 |
| Worst component error | 15.53859 | 16.10511 |

On the repeatedly inspected development-validation character, mean per-pair RMS changed from 0.36815 to 0.27976, moving RMS from 0.63343 to 0.52091, and static RMS from 0.25171 to 0.17781. These are not independent test results. Two mouth controls still failed to beat the zero-motion moving-error baseline at the final milestone. The continuation check failed; best remains the inherited 60k checkpoint. No protected test data was opened.

## Runtime

The 500-update run used FP32 CUDA, pose batch 8, and one intra-op / one inter-op CPU thread. The five reported throughput samples ranged from 15.45 to 16.42 updates/s. Nine telemetry samples recorded CPU temperature up to 45°C and GPU temperature up to 46°C; peak PyTorch allocated memory was approximately 693 MiB. This is a short smoke run, not a long-duration thermal or performance guarantee.

## Next research objectives

- Expand the approved training set with family-aware splits, keeping historical holdouts protected.
- Validate coordinate conventions and improve direction and amplitude together.
- Evaluate whole-character motion relations and worst-case errors alongside average errors.
- Develop executable PSD-to-rig practice exports and a viewer that renders the exported mesh and parameters.
- Add supervised hierarchy and multi-parameter interaction only when suitable labels are available.

The current architecture is a single-parameter deformation predictor with whole-character context. Learned hierarchy, physical simulation and learned multi-parameter interactions are not established capabilities.

This public summary intentionally excludes asset identities and origins, private permissions, raw logs, file paths, source inventories, model weights, textures, SDKs and private dataset manifests.
