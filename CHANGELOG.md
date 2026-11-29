# Changelog

## Unreleased

### 2026-11-29 — Local research update (unreleased)

- Expanded the whole-body rig network from 7 to 13 controls (11,166,560 parameters). Local migration tests reported preservation of legacy predictions and AdamW state.
- CUDA Graph forward/backward reached 37.99 updates/s in a short warmed-up batch-8 benchmark on an RTX 3050 Laptop GPU (6 GB); sustained throughput and the 120 updates/s target remain unverified.
- Evaluated three Foundation training variants: V2 added geometry augmentation and practice-only pose interpolation; V3 introduced robust loss, frozen-teacher distillation and motion-slope supervision; V4 added binding, direction and magnitude supervision with per-record normalization.
- Validation moving/static RMS at the protected 62k research checkpoint were 0.8783/0.1278. V3 ended at 66k with 0.8969/0.1419; V4 stopped at 65k with 0.9032/0.2018 after three consecutive validation regressions. V4 briefly reached moving RMS 0.8761 at 62.5k but did not pass the full continuation gate. Official best remains 60k; research best remains 62k. These runs do not establish generalization improvements over the protected checkpoint.
- Independently exported and structurally audited a local hair-physics runtime bundle; dynamic equivalence has not been measured. Physics training is deferred.
- Next research direction: an anatomy-guided representation of character parts, spatial relationships and functional motion, initially trained separately from the rig network. This is planned work, not a validated capability.
- This update documents local research only. New trainer source, assets, datasets, weights, SDKs and private permission records are not included in this commit.

### Training and data tools

- Added local asset discovery and snapshot extraction, including source metadata, visual audits and an optional PSD2Live teacher adapter. PSD2Live outputs are candidate supervision in explicitly enabled experiments.
- Added parameter-specific Real Rig heads, guarded and curriculum training variants, full-body Extreme variants and a unified rig research trainer.
- Added bounded replay experiments for blink deformation, learning rate, gradient balancing and projection, and right-eye gate learning. Eligible milestones can be saved separately with model and optimizer state.
- Added local dashboards, thermal supervision, and interruption checks during texture and snapshot loading.

### Diagnostics and preview fixes

- Added three-way comparisons of the original rig, baseline and candidate with shared pose and framing, plus moving and static error breakdowns and drawable isolation.
- Textured comparisons use Cubism Core render orders while preserving the stored geometry and evaluator. Texture compositing remains a preview of selected rig attributes.
- Added geometry provenance checks, identity-delta verification tooling and a Real Rig to Unified conversion audit.

### Experimental results and limits

- Short replay runs with gradient projection produced eligible intermediate checkpoints, but later checkpoints could regress on older exam poses. These results did not meet mastery.
- Learning the right-eye gate alongside its head modestly improved affected-region precision and static RMS at an eligible milestone. Static leakage and large deformation errors remain, and both branches failed the old-exam maximum error requirement at the last milestone.
- UnifiedRig, the PSD2Live adapter and the training variants are research tools. The release does not include model assets, textures, datasets, SDK binaries, generated comparisons or checkpoints.
