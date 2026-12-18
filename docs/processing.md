# Processing recorded observations

Numerical payloads in dataset 1.0.0 are immutable copies of the public paper release. Reprocessing writes into a new output directory and never replaces those files. Source wrappers expose the original algorithms; the private historical archive is the input store, not a second maintained pipeline.

Use `configs/paper/<configuration>/<take>.json` as a starting point. Each records published role, physical identity, geometry/profile, baseline and contact parameters, tracking start/query frame, sampling seed and selected-point recipe. Input archive paths refer to the private workspace; resolve them beneath your own archive root. Null execution provenance remains unknown. A configuration is not proof that a full historical command sequence has been recovered.

For a BrownSandwich export replay, provide the original session, its alignment and geometry profile, set baseline duration to 45 seconds, use `--pose-source joint`, and use the take's exact contact threshold and maximum distance. `pokertrace export --help` lists the flags. Always pass `--output` outside the source session. Missing joint poses remain missing; never switch to raw poses to fill gaps. The release validation report records exact comparison of pose/force/contact fields from a representative replay.

Workflow: explicit scan registration and manual selections → segmentation and bottom completion → anchors/masks → recorded tag detections to offline joint poses → per-frame export → shared candidate sampling → per-take projection/tracking → triangulation/motion scoring → independent point selection → packaging and checks. GPU tracking and manual segmentation are separate from the CPU export replay.

Packaging requires `--session`, `--output`, `--tracking-dir`, `--mesh-dir`, `--overlay-dir`, `--rig-mesh`, and the correct `--calib-dir`. Output must be empty. `--rig-mesh` is support CAD, with mm units and its own origin. The README generator reports actual package facts instead of carrying historical C9 statistics into new objects. This changes generated prose, not historical scientific payloads.

Scripts promoted from logs are under `_pipeline/scripts/diagnostics/`. They preserve useful experimental diagnostics, but some retain archive-specific case lists; they are not acceptance entry points for a new object. The maintained capture gates and explicit recipes are the first-release interface. Separately parameterizing every historical diagnostic remains follow-up work.

Future accepted fixes must enter this repository with a test and versioned recipe. The personal repository pins its commit, holds session evidence/configuration and backup pointers, and does not maintain an independently edited copy. Superseded captures remain archived and excluded from the default catalog.
