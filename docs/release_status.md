# Release 0.1.0 scope

The owner prioritized an online first release before vacation. This release targets native access to the 14 immutable processed takes, provenance/caveats, a usable CPU reader/validator, and the extracted source with separate processing/acquisition boundaries.

Release reports record the actual checks. Hardware acceptance is pending next week's lab session. GPU tracking and the CUDA-only BrownSandwich solver were not validated in the release environment because the NVIDIA driver is unavailable. Do not treat either as passed.

The complete BrownSandwich solver preprocessing builder and final solver outputs/configurations for the other objects are not available from the capture packages alone. The existing solver demo remains available upstream. Per-object capture/processing configurations are provided now; missing simulation-specific preprocessing/configuration is explicit follow-up work, not an invented default.

Stages 1 and 2 are complete. The initial-release portions of Stages 3–6 can ship after their recorded checks; full portability of every historical diagnostic, GPU end-to-end reproduction, all-object solver result bundles and physical acceptance remain open. Publication does not imply those broader criteria are complete.
