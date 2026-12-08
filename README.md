# MintoAI AutoRig

**Neural rig authoring for 2D digital characters.**

MintoAI AutoRig is an open-source research project by MintoAI Labs, combining neural networks, computational geometry and supervised mesh deformation to automate 2D character rigging. Its objective is to generate editable, portable rigs from layered character artwork.

**Development status:** active research. This repository contains earlier research implementations and public documentation. It is not a production AutoRig release or a distribution of trained model weights.

## Research architecture

The current target architecture comprises five neural modules, designed for independent task execution and cooperation through documented, versioned interfaces.

| Module | Parameter ceiling | Research objective | Status |
| --- | ---: | --- | --- |
| Foundation | 50M | Character geometry, binding, keyforms and complete base rig generation | Active research |
| Anatomy | 20M | Structural relationships, attachments and anatomically informed deformation | Active research |
| Physics Neural | 25M | Physically characteristic mesh deformation and secondary motion during rig authoring | Planned |
| Motion Neural | 15M | Compound controls, temporal behavior and motion continuity | Planned |
| Integration Neural | 15M | Knowledge fusion, conflict resolution and final rig refinement | Planned |
| **Total** | **125M** | **Maximum neural parameter budget** | **Target architecture** |

These allocations are design ceilings, not the size of a released or fully trained system. Foundation is intended to generate a usable rig independently within its supported scope; specialist modules improve its capabilities rather than supply intentionally missing core functionality. Capacity expansion requires evidence of improved capability, generalization and acceptable resource cost.

## Product boundaries

**AutoRig and MintoSDK are separate projects.**

| | MintoAI AutoRig | MintoSDK |
| --- | --- | --- |
| Purpose | Neural-assisted rig creation and refinement | Rig evaluation and real-time execution |
| Primary stage | Authoring | Deployment and application integration |
| Output | Editable, exportable rig assets | Evaluated geometry and rendered character output |
| Neural dependency | Neural models are used for rig authoring | Exported rigs must run without the rig-authoring networks |

The SDK is developed separately and is not a component of the AutoRig neural architecture. Its compiler, runtime, renderer and independent algorithmic physics engine (R05) are not included in the 125M parameter budget. R05 is distinct from the planned Physics Neural module: the latter aims to author physically characteristic mesh behavior; R05 provides optional simulation and user-controlled physics adjustments in SDK-based applications.

The projects are intended to interoperate through documented asset formats and interfaces, not through a mandatory shared neural runtime.

## Deployment objective

```mermaid
flowchart TD
    subgraph A["AutoRig: authoring"]
        A1["Layered character artwork"] --> A2["Neural rig generation and refinement"]
        A2 --> A3["Editable rig"]
    end
    A3 --> B["Portable rig asset / export"]
    subgraph C["MintoSDK: independent execution"]
        C1["Rig evaluation"] --> C2["Optional runtime physics"]
        C2 --> C3["Real-time rendering"]
    end
    B --> C1
    D["Tracking / control inputs"] --> C1
```

Exported rigs must preserve supported learned deformation, compound controls and motion behavior without requiring the rig-generation networks, their checkpoints or a remote authoring service during normal livestreaming or application use. Optional SDK physics must not erase or duplicate authored motion. Unrelated tracking technology is outside this dependency requirement.

The final export representation and runtime compatibility guarantees remain under development.

## Research progress

**Latest update (2026-12-09):** [Development progress and current limitations](research/2026-12-09-development-update.md).

- A clean-sheet Foundation architecture is under investigation, with earlier networks preserved as research comparators.
- Anatomy research is investigating variable-layout structural evidence, projected deformation and standalone task interfaces.
- Experimental export and independent execution paths have been evaluated on procedural fixtures. These checks establish scoped engineering compatibility, not complete learned-rig fidelity.
- Robust multi-control behavior, interpolation and bounded extrapolation, real-character generalization and full SDK-only execution remain research and acceptance objectives.

No complete 125M neural system, production-quality autonomous rigging pipeline or commercial runtime performance claim is made here. New experimental implementations and weights are not necessarily available in this public repository.

## Source tree

- `training/`: experimental trainers, geometry rules and evaluation tools.
- `extractor/`: local rig-data extraction and validation tools.
- `research/`: published research summaries.
- [Legacy training guide](TRAINING_GUIDE_V06.md): earlier UnifiedRig implementation.
- [WholeBody V2 research update](research/2026-11-29-wholebody-v2.md): historical 11.16M architecture and initial results.
- [Changelog](CHANGELOG.md): development history.

## Data and licensing

Use only appropriately authorized data and third-party software. Private assets, extracted datasets, permission records, credentials, third-party SDK binaries and model weights are not distributed in this repository.

AutoRig source code is licensed under the [GNU Affero General Public License v3.0](LICENSE), subject to applicable [third-party notices](THIRD_PARTY_NOTICES.md). This license statement applies to AutoRig and does not establish licensing terms for the separate MintoSDK project or other products.

MintoAI is not affiliated with Live2D Inc.
