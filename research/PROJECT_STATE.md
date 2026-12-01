# MintoAI AutoRig — Research state

Updated: 2026-12-01. This is the public-safe continuity record for the open-source research project. It records completed experiments and planned work, not a release announcement.

## Direction

- Current priority: complete and validate the open-source autonomous 2D rigging pipeline. Commercial product development is deferred.
- Long-term direction: an independent rig format and SDK; the research extraction workflow is not the intended production runtime.
- Keep neural parameter budgets subject to project-owner approval. Do not increase model size merely to compensate for an unexamined objective or representation.
- Prefer bounded, reproducible research suited to a laptop. Consolidate experiments, preserve original checkpoints, and distinguish verified results from hypotheses.
- Store durable scripts under the local project research directory, not Downloads. Commit reviewed, publishable source and sanitized results. Never publish private assets, extracted datasets, permission records, credentials, SDK binaries or weights without appropriate authorization.

## Research source confidentiality

- Do not save, upload, reproduce, identify, cite or list confidential research sources in repository content, commits, logs, public reports, documentation or AI handoff records, including sources authorized for internal use.
- Authorization to use material for training or to distribute resulting weights is not authorization to disclose the original material or its provenance. Treat those permissions separately.
- Publish only reviewed project-owned code, non-identifying aggregate metrics, technical methods and sanitized research decisions. Remove identifying names, URLs, source paths, fingerprints, per-source metadata and agreement details from public exports.
- Respect applicable third-party license and attribution obligations. If a required notice would conflict with confidentiality, stop publication of the affected material until the rights and disclosure scope are resolved. Do not invent attribution or claim ownership of third-party assets.
- This policy records no identities, source inventory or private agreement details. Do not create a separate repository or AI handoff inventory of confidential sources.

## Foundation status

The experimental whole-body Foundation has 11,156,192 parameters. The retained anchor is step 60,000; the experimental 61,000-step checkpoint did not pass the original retention guard. Seven controls are evaluated across 202 training and 35 development-validation model/control pairs. Protected final test data remain unopened. Repeated use of development validation means its results are not an independent final generalization test.

### F02 — Binding and deformation recovery (closed)

Audits identified collapsed predicted gates, direct residual dominance, and strongly attenuated gradients in the gated raw branch. These are observations, not a complete causal account.

All attempted recovery candidates failed the full retention guard. No replacement of the official anchor was approved.

| Method | Development validation RMS | Moving RMS | Static RMS | Retention conditions failed vs 61k |
|---|---:|---:|---:|---:|
| 61k reference | 0.480931 | 0.917407 | 0.105214 | 0 |
| V5 recovery | 0.642972 | 0.918647 | 0.409272 | 123 |
| V6 recovery | 0.531914 | 0.945098 | 0.146669 | 168 |
| V6 control | 0.468790 | 0.881442 | 0.139163 | 33 |
| Linear head ridge | 0.468121 | 0.898296 | 0.091490 | 12 |
| Constrained ridge screen | 0.479277 | 0.915391 | 0.103283 | 2 |

The linear-head experiment changed only 2,570 parameters in memory and used no optimizer updates. Relative to the 60k retention guard, it resolved 48 existing conditions and introduced two new ones (200 to 154 failures). Constrained ridge reduced new regressions but yielded too little improvement. These are counts of conditions, not counts of distinct models. Neither candidate passed.

### F03 — Representation Intelligence (active)

F03.01 completed: per-record least-squares motion-basis oracle, fitting practice poses and evaluating disjoint exam poses. No neural forward passes, optimizer updates or checkpoint writes.

| Basis | Train moving RMS | Development-validation moving RMS |
|---|---:|---:|
| Legacy5 | 0.026115 | 0.033688 |
| Chebyshev5 | 0.026993 | 0.030548 |
| Linear5 | 0.024743 | 0.036203 |
| Linear9 | 0.009509 | 0.009842 |
| Linear13 | 0.004281 | 0.006233 |
| Cubic7 | 0.015582 | 0.018090 |
| Cubic11 | 0.007824 | 0.009967 |

Linear13 was selected using train oracle error and compactness. Its development-validation oracle moving RMS is 147.19 times lower than the 61k neural reference, and about 5.41 times lower than the Legacy5 oracle. This is a conditional reconstruction result with per-record target-derived coefficients, including practice targets for validation records. It is not a 147x improvement in autonomous rigging or evidence of generalization to unseen characters. Linear13 has full effective rank on the surveyed records; the truncated-power basis median condition number is about 235.2. Investigate better-conditioned nodal coordinates.

F03.02 pending: frozen-feature coefficient probes for neutral-centered Linear13, comparing direct spline prediction and legacy-plus-spline residual prediction. Fit only training records, use no backpropagation, evaluate development validation without adapting to its targets. The proposed local script is `research/foundation/F03_CoefficientProbe.py`; its execution and availability have not yet been verified. F03.01 script is intended to be preserved as `research/foundation/F03_MotionRepresentation.py`. The existing driver is intended for `research/foundation/drivers/F02_RecoverySprint01_R3.py`. These are local paths, not claims that these files exist in this repository.

Next: inspect F03.02 results before deciding whether the frozen encoder supports the richer basis. Then investigate spatial support, control relationships, knowledge integration, and independently held-out generalization. Do not approve a new architecture or added parameter budget before evidence and owner approval.

## Other workstreams

Anatomy and other modules are separate research workstreams; their latest verified state is not included in this Foundation handoff. Obtain their own reports before changing their architecture or checkpoints.

## Handoff rules

1. Read this file and the relevant source before continuing.
2. Confirm actual local files, hashes, approved data plan and writer locks; do not assume that every local experiment has been committed.
3. Update this record with verified metrics, failures, limitations and next steps at meaningful milestones.
4. Keep the public repository free of private data and unreviewed material. No commercial split is currently required.
