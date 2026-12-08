# Development update — 2026-12-09

## AutoRig

Recent experiments have produced an editable rig from layered character artwork. Mesh generation, texture extraction, parameter-driven deformation and runtime playback have been tested on a real character.

The process still requires manual layer grouping, semantic assignments and authored deformation. Automatic rigging quality remains poor. The current character test has a mesh/deformation defect affecting a skin region near the mouth. Head rotation is still largely 2D, and generalization to unseen characters has not been established.

## Minto Editor

The internal prototype now includes PSD layer intake (tested on a limited sample), direct mesh editing, multi-axis keyforms, warp and rotation deformers, masks, draw order, timeline editing and physics preview. Saving, reopening and model export have been tested on an earlier build.

The interface is not yet suitable for professional work. Bones, IK, skinning, advanced animation curves and blending are still missing or incomplete. The latest build has not passed full integration testing.

Editor is intended for manual and AI-assisted rigging and animation, including VTubers and 2D game characters. Manual authoring will not require AutoRig.

## MintoSDK and physics

An internal native C++ SDK candidate supports model evaluation, CPU rendering and optional physics. Recent experiments include hierarchical deformation, depth projection, material-based simulation and multiple independent physics bodies.

Runtime capabilities, APIs and performance still need further development. Some physics integration tests have unresolved numerical discrepancies. Production performance has not been established.

## Next steps

- Improve mesh topology, semantic binding, anatomical deformation and rig quality.
- Rework the Editor interface and expand manual rigging and animation tools.
- Extend the SDK and validate export/runtime compatibility.
- Obtain authorized training data and evaluate AutoRig on unseen characters.

Minto Studio and Minto Layer remain part of the planned ecosystem.

We are looking for layered PSDs, rigged characters and reference motion/deformation data from artists and riggers. Research use will be subject to the rights holder's permission and agreed terms. Contributed artwork and rigs will not be directly commercialized without permission.

The project remains in research and early development. We intend to publish open-source Alpha and Beta versions before introducing commercial products, with scope and licensing determined separately for each product. No public release date has been set.

This repository contains public research material and does not include all current internal implementations or trained weights.
