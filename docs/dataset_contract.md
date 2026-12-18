# PokeRTrace native dataset contract 1.0.0

Status: additive contract implemented for dataset 1.0.0. Dataset, schema and code versions are independent. `paper-v1` identifies the immutable migrated paper release. Migration preserves the 287 scientific payload hashes, assign a dataset version such as `paper-v1`, and pin an immutable HF commit. Tags are convenient names; record the underlying commit, since tags can move.

## Roots, identities and layout

Portable paths are relative to explicitly named roots. `workspace` means `/home/ruihan/catkin_ws` in this audit; `outer_zip` means the supplied ZIP and its nested member paths. A public `payload_root` is relative to the future dataset repository. Never interpret a public path as a local workstation absolute path. `metadata/` here contains proposals and lineage records, not a Stage 4 payload staging tree.

```text
README.md                    # dataset card; limits, roles, citation and access
LICENSE / CITATION.cff / CHANGELOG.md
dataset_manifest.json        # versions, code/data/model references, take index
metadata/takes.parquet       # discoverable take rows (JSONL/CSV also allowed)
metadata/files.jsonl         # one path, byte count, SHA-256 and modality per file
splits/paper.json
objects/<object_id>/<take>/
  metadata.json / validation.json / CAVEATS.md
  calibration/ scene/ rig/ tracking/ videos/   # unchanged native payloads
previews/<object_id>/
legacy/manifest.json          # original archive checksums and alias provenance
```

Fourteen stable IDs are exactly those in `paper_splits.json`; do not renumber Cow take3 to take1. Public configuration IDs differ from physical identities. Both Kiwi configurations share `kiwi-plush-01`, supported by the capture plan; cross-configuration surface correspondence is unknown. Candidate IDs are scoped to a template/configuration. Additional qualitative captures must not be merged into quantitative benchmark claims. Single-capture Octopus/BreadLoaf retain published `fit` roles and have no held-out validation take.

Native object/take folders permit selective downloads. For example, a future reader requests `objects/BrownSandwich/take1/**` plus manifest and take metadata at a fixed revision through the Hub client. The Hub supports revision and file-pattern selection ([download documentation](https://huggingface.co/docs/huggingface_hub/guides/download)). Expose the take table as an explicit metadata configuration in the dataset card ([repository structure](https://huggingface.co/docs/datasets/repository_structure)). Generic `load_dataset()` does **not** automatically interpret the scientific relationships among nested HDF5, mesh, CSV, JSON and MP4 files; native readers must do that.

## Required metadata and validation

The schemas in `schemas/` cover dataset manifest, take metadata, file records, paper roles, provenance and validation. All require a schema version; missing scientific provenance is explicit null plus a gap explanation. No guessed execution commit or inferred sensor timestamps. `file_comparison.jsonl` is an audit format, distinct from the future public file inventory.

Per take: stable IDs and physical configuration; role/category; timeline/frame count; modalities; camera order; candidate/selected counts; tracking start; force and pose convention; geometry profile; aliases; source observations/scan/calibration/recipes; checksum inventory; validation status and accepted exceptions. Preserve per-take original calibration and generated geometry snapshot. Missing public geometry is recoverable as additive metadata from the local processed snapshot but must be labeled a migration addition, not an original archive member.

Validation has separate structural and scientific states. This audit's `audit_pass_with_scope_limits` does not mean every historical gate passed. Store failed gate name, original threshold/metric, report hash, acceptance rationale and authority/date where documented. Preserve unresolved and not-run states. Never collapse Cow take3's circular-envelope failure into `passed=true`. Per-session caveats are discoverable before downloading large payloads.

## Native payload contract

| Payload | Required interpretation |
|---|---|
| `calibration/cameras.json` | Object containing `world_frame`, `transform_convention`, and `cameras` mapping serial → calibration. `T_world_from_cam` maps camera coordinates to world. Do not invert because the storage dictionary's source label uses an arrow. |
| `calibration/world_frame.json` | Reference camera optical axes: +X right, +Y down, +Z forward. Not Z-up. Scan transform is a **similarity**: `x_world = scale * R @ x_scan + t`. World template is already transformed. |
| `videos/<serial>.mp4` | 640×480 encoded rectified RGB, full session timeline. Use `K_undistorted`; raw intrinsics and distortion are provenance. Paper takes have three cameras and zero recorded distortion coefficients; future readers must honor flags/values rather than assume zero. Header fps is playback metadata; physical time is the timestamp CSV. |
| `videos/timestamps.csv` | `frame,timestamp,t_relative`; zero-based positional frame, Unix host recorder seconds, relative seconds from first row. Irregular spacing retained. No per-camera exposure timestamp or independent tactile sample timestamp. |
| `rig/rig_pose.csv` | `frame,timestamp,tx,ty,tz,qx,qy,qz,qw`. Metres, world-from-rig, unit quaternion scalar last (xyzw). Missing pose rows remain present as NaN/blank. |
| `rig/force.csv` | `frame,timestamp,fx,fy,fz,contact_flag,cx,cy,cz`. Newtons on object, world frame, per-taxel baseline subtracted and summed, then rotated and negated. Contact point is unsnapped tactile position in metres. Flags are not substitutes for pose-validity masks. |
| Geometry profile, path identified by metadata | Seven takes have standalone snapshots, under `rig/rig_geometry.json`, `rig/geometry_config.json`, `rig/rig_geometry_profile.json`, or `calibration/cheeseblock_20261109.json`; seven omit a standalone profile. `geometry_profile_path` is explicit or null. New metadata retains full `pose_provenance`, profile, lever/rotation and uncertainty. Never resolve historical processing through `current_geometry.json`. |
| `rig/rig_mesh.stl` | AprilTag support CAD, **millimetres**, separate origin; not tactile-tip geometry. Historical display transform and physical contact transform must be separately identified. |
| `scene/plush_template_world.obj` | Coloured processed surface; observed and synthesized bottom vertices; non-watertight. Do not change vertex/face order or assume raw OBJ index equals the indexed loader representation. |
| `scene/observed_surface_mask.npy` | Boolean per indexed vertex; True observed, False synthesized. `np.load(..., allow_pickle=False)`. |
| `scene/anchor_region.json` | Zero-based `anchor_vertex_ids` in the same indexed mesh; `n_vertices_total` must equal mask length. Anchor/mask provenance and plane convention preserved. |
| `scene/table_plane.json` | Preserve stored point/normal or equation fields. Normalize only in computation with consistent `d`; orient “above” by recorded physical evidence. Optical-world y/z are not gravity axes. |

HDF5 conventions (see `evidence/take_observations.json` for exact shapes, dtypes, attributes, array hashes):

- `sample_points.h5`: `point_id (400,)`, `xyz_rest_world (400,3)` metres, `face_id (400,)` zero-based indexed triangles, `barycentric (400,3)`, candidate `observed_surface`, `initial_uv (400,C,2)`, `initial_visibility`, camera serials/reliability. Preserve sampling seed and source mesh/observed-mask attributes. Joining IDs across takes requires identical template identity, not merely equal integers.
- `tracks_all_candidates.h5`: `uv (400,T,C,2)` rectified pixels, `visibility (400,T,C)`, `confidence (400,T,C)`, camera serials and point IDs. The shipped all-candidate files do **not** contain triangulated XYZ; those are a local intermediate and the selected file.
- `tracks_selected_100.h5`: `uv (100,T,C,2)`, visibility/confidence/reprojection arrays `(100,T,C)`, `xyz_triangulated (100,T,3)` metres, `triangulation_valid (100,T)`, `xyz_rest_world (100,3)`, selected IDs and motion/selection diagnostics. Explicit camera axes prevent confusing C=3 with XYZ=3. Camera order comes from `camera_serials`, never a filesystem listing.
- `motion_scores.h5`: candidate-level score diagnostics, full `(400,T)` displacement, IDs/rest geometry; retain original attributes. Fields such as image-fallback scores and valid coverage are not a claim of full 3D validity.
- All files retain full T including leading untracked frames. `start_frame`/`query_frame` identify the first tracked reference. NaNs before the start mean “not tracked,” not zero motion or unusable RGB. Visibility, confidence and triangulation validity are separate masks. A selected image-only point can have all-NaN XYZ and still have valid 2D evidence.
- Per-point diagnostic units follow their producing code/attributes: sampling positions, anchor distance, motion score, displacement and pre-contact motion are **metres**; `score_motion.py` multiplies them by 1000 for printed millimetres. Attributes explicitly suffixed `_mm` use millimetres. Reprojection is pixels; selection ranks/counts and normalized score terms are dimensionless. Do not combine image and 3D score sources as calibrated identical magnitudes. Schema validators must inspect fields, not infer units from numeric scale.

For mesh indexing, the initial compatibility path pins Open3D 0.19.0's `enable_post_processing=True` behavior and the vertex/triangle array hashes in this audit. A CPU-only reader may expose OBJ bytes and sidecars without importing Open3D. Before offering interpreted anchors, implement a lightweight index-preserving loader or use the optional pinned mesh extra and verify hashes. A future explicit vertex/face sidecar would be an additive migration artifact with its own checksum; any reordered mesh is a breaking derived representation requiring an index map.

## Compatibility and versioning rules

Initial migration changes layout and adds documentation/metadata only. Preserve filenames below each take, array values/dtypes/order, frame IDs, NaNs, videos, force conventions and checksums. Keep legacy object aliases in provenance. Record old ZIP checksum and old member → new path mapping. Never overwrite the immutable paper-compatible revision.

Changing force sign, coordinate frame, calibration, contact flags, sample selection, geometry, vertex order or timeline is a **new numerical dataset revision**, with a changelog and explicit old/new mapping, even if a fix seems obvious. Schema major versions cover incompatible interpretation; code tags independently identify algorithms. A metadata-only correction can advance dataset metadata revision while preserving scientific-file hashes. Demo solver artifacts remain separate and versioned independently until their upstream builder is supplied.

Owner selected CC BY 4.0 for owned dataset/documentation and MIT for owned code. Unknown component licenses remain blank/null; preserve known third-party terms and references. Destination: https://huggingface.co/datasets/Ruihan28/PokeRTrace. The first publication is processed-only; raw observations/full intermediates remain in private storage referenced by the personal repository. See `owner_decisions.json` and `third_party_references.md`.
