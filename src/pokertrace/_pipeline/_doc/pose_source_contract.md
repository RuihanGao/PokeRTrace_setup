# Rig → tactile → contact → world-force pose contract

Implemented 2026-10-11. `playback_session.tactile_pose_for_row` is the shared resolver
used by dataset export, preview/viewers and the joint contact-review adapter.

Updated 2026-10-12: current secured C10 processing uses the versioned physical
profile in `scripts/rig_tracking/config/current_geometry.json` (143.861165227 mm).
Both dataset and HTML CLIs accept `--geometry-config`; its measurement chain is
validated and contradictory numeric overrides fail. HTML also uses its 15.7 mm
cap-CAD-origin-to-contact distance. The 144.86 mm example below documents the
previous diagnostic, not the current physical profile. Historical exports keep
their stored geometry. See the profile README for the full datum chain.

- `--pose-source raw`: explicit historical export. Reads `rig_pose` and recorded
  `tactile_pose`; a missing legacy tactile key derives the historical default geometry.
  This retains old behavior and does not claim corrected calibration or joint solving.
- `--pose-source smoothed`: selects both stored `rig_pose_smoothed` and
  `tactile_pose_smoothed`. Preserves their values/nulls. Dataset export infers the
  historical relative transform from the first complete pair, validates all subsequent
  pairs against it, and records it in `pose_provenance`. An explicitly supplied geometry
  must agree. C9 uses `(I, [0,0,-0.1422])` metres. No solve or smoothing happens at export.
- `--pose-source joint --tactile-offset-m 0.14486`: selects `rig_pose_joint` and
  **derives** the matching tactile pose, ignoring stale raw tactile fields. The offset
  is explicit; no default physical lever is inferred. This command consumes existing
  joint fields; it does not run an estimator. Use the established
  `offline_refusion.fuse_session_joint` to prepare them in an authorized sibling session.
  For the current C10 investigation the existing diagnostic cache is reused, without
  rewriting its source manifest or delivering an unvalidated corrected package.

Legacy field selection remains available: `--pose-field rig_pose_smoothed` automatically
pairs `tactile_pose_smoothed`; `--tactile-field derive` requests explicit geometry instead.
A conflicting tactile suffix, missing corrected pose key, or missing corrected tactile
key raises `ValueError`. Do not combine `--pose-source` with the field options.
The API accepts a full `(R_rig_tactile, t_rig_tactile)` transform; the CLI axial lever
uses inherited identity rotation. Identity sensor-to-rig rotation is not independently
validated by this change.

A null corrected rig pose yields null tactile/contact/world-force geometry, even with a
stale raw tactile field present. A null selected stored tactile field remains null; it
is not silently filled by recomposition. Explicit derivation selects a different mode
and derives from the selected rig only. Raw sensor values, timestamps and source index
are independent of geometry. Contact flags depend on forces, not pose availability.

`force_on_object_world_calibrated = -R_world_tactile @ sum_taxels(raw - baseline)`.
The contact position is the matching tactile translation when the original contact flag
is true. Do not use the undeformed mesh as the pressed contact surface.

For existing deliveries, `sparse_tracking.correct_pose_delivery.reproject_dataset`
retains original baseline, sensor fields and contact flags, verifies their agreement
with source samples, and changes only geometry/world-force fields. This avoids changing
classification when a later exporter has different defaults. It clears stale snapped
points. The package's own CSV writer emits plain numeric scalars and blanks for missing
poses. Preserve the package's positional frame numbering and timestamps; source indices
are also retained in provenance samples.

C9 repair reproduction (writes a new sibling and refuses an existing destination):

```bash
~/.sam2_venv/bin/python logs/20261011/create_c9_corrected_delivery.py
~/.sam2_venv/bin/python logs/20261011/finalize_c9_documentation.py
~/.sam2_venv/bin/python logs/20261011/audit_c9_corrected_delivery.py
```

The final delivery additionally contains `rig/validate_pose_layer.py`, requiring only
NumPy/SciPy and the package itself. It checks rig/tactile CSVs, force rotation/baseline,
contact flags, timestamps, nulls and preserved-asset SHA-256 hashes. The historical
August HTML comparison is recorded in `rig/validation.json`.

The live recorder remains one selected tag per camera, pose averaging and temporal
smoothing. Its labels now say so explicitly. No live joint integration or hardware
recording occurred in this repair. The offline joint estimator and SE(3) smoother were
reused, not replaced.

Structural validation and preview equivalence do not certify physical accuracy. C10's
2 mm acceptance failure remains open; see `logs/20261011/c10_physical_datum_protocol.md`.
