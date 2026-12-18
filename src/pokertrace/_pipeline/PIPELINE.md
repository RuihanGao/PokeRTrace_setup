# PIPELINE.md — capturing and packaging a deformation dataset

End-to-end procedure for one object, from a cold lab to a verified package. Every command
below was executed on 2026-11-02 to produce `data/packages/c11_poke_v1`; the numbers quoted as
"c11 reference" are what a healthy run looks like. A second object the same day
(`YellowToast_poke_v2`) is quoted where it adds a second data point or a harder case.

Read `CLAUDE.md` first for the rig geometry and the Known Issues list. The issues are not
background reading — several of them silently produce a package that passes its own checks and
is still wrong.

**Companion documents:**

| | |
|---|---|
| `OPERATOR_GUIDE.md` | the at-the-laptop runbook — physical technique, what to watch, decision points |
| `scripts/capture_gates/` | one gate command per stage; run these instead of re-deriving a measurement |
| `.claude/skills/capture-dataset/` | the skill that drives a session, with `references/GATES.md` (every threshold + provenance) |

---

## Standing protocol (settled 2026-11-09)

These three are not advice; they are how every session is run from now on.

1. **The marker board is permanently fixed to the tabletop, for every object.** It is the
   reference that decides whether the cameras moved and therefore whether the extrinsics must be
   re-fitted: `compare_aim.py` compares the board tags' pixel positions between two
   `check_aim.py` runs, and that only means "a camera moved" because the board itself cannot.
   Sub-pixel → reuse the extrinsics. A few pixels → re-fit. Tens → a pole was knocked. **Never
   move the board.** On 2026-11-09 the board margins came back byte-identical (65 / 94 / 42 px)
   across an object reposition and a Polycam scan, which is what licensed reusing extrinsics
   fitted a week earlier.

2. **If the aim is wrong, move the OBJECT — never the camera poles.** All three cameras share
   one frame, so re-aiming one invalidates the extrinsics and every artifact fitted against
   them. Moving the object changes nothing that is calibrated.
   `scripts/rig_tracking/place_object_preview.py` is the live tool: it detects the board tags
   **and** the rig tags, so the operator holds the rig in poke position and slides the object
   until every camera keeps ≥2 rig tags.

3. **Two takes per object**, recorded back to back with the scene untouched. Both takes share
   one Polycam scan, one registration, one table plane, one template, one anchor region and one
   calibration — Stages 2 and 4 are run once. Give the second take a fresh `--output` name
   (rule 3 below) and package them as `<OBJ>_poke_v1_take1` / `_take2`; **do not** use
   `_v1`/`_v2`, which in this repo means "v2 supersedes v1". To make the takes comparable point
   for point, copy take 1's `sample_points.h5` and re-run only `project_candidates.py` on it.

4. **Prefix every artifact with the object, even inside one date.** Two objects can share a
   date tag — YellowPuff and BrownSandwich were both captured on 2026-11-09 — and because
   **recorders APPEND rather than replace**, a second `static_registration_<DATE>` would have
   been silently blended into the first object's session. Prefix the session names, the gate
   JSONs, `table_plane`, `mesh_alignment` and `picked_corners`. **`ls` for collisions before
   the first recording**, not after.

---

## The five rules that cause most failures

1. **Calibration freezes into every recording at capture time.** `rig_fusion_live.py --record`
   copies the current intrinsics, extrinsics and rig geometry into the session's
   `camera_meta.json`. Re-fitting extrinsics afterwards does nothing for an already-recorded
   session. **Extrinsics must be final before Stage 2.**
2. **Don't touch any pole after Stage 1.** All three cameras share one frame; re-aiming one
   shifts the others. Everything from Stage 2 on is fitted against where they sit.
   `compare_aim.py` is the 30-second check.
3. **Recorders APPEND, they never replace.** Always a fresh `--output` name. Blending two
   sessions has silently corrupted this project's data twice.
4. **Never seed anything on frame 0, and never hardcode a reference frame index.** The first
   ~11–16 frames are an auto-exposure ramp *and* an unconverged white balance (R−B drifts
   +41 → −6 over the first ~60 s). `run_cotracker.py` detects the settled frame itself; any
   new step must use `first_exposed_frame()`. A hardcoded index also breaks the moment a trim
   moves the tracked window — that is exactly how `render_overlays.py`'s on-object QC
   silently stopped working.
5. **A passing check count proves nothing on its own.** `c10_poke_v1` passed 26/26 and was
   unusable. Always finish with the physical audit in Stage 7.

---

## Stage 0 — Pre-flight (~10 min)

```bash
lsusb -t                      # each D415: 5 sub-devices at 5000M. 480M => replug.
rs-enumerate-devices -S       # 3 serials, firmware all equal to "recommended"
```

Serials: `104122064031` (world frame), `104122064169`, `145522066514`.

Check every camera sees the whole marker board (tag IDs 10–13) with margin, and the object
with headroom above it for the rig. Re-aim now if not — this is the last moment it is free.

```bash
cd scripts/rig_tracking && python3 multi_cam_preview.py        # crosshair preview; q to quit
python3 capture_aim_reference.py --output logs/<DATE>/aim_reference.png --save-individual
```

**Gate:** all three cameras decode all four board tags. c11 reference: edge margins 42–166 px.

**`check_aim`'s object-size FAIL is often a detector artifact.** The blob is tuned for a
*saturated* object on pale wood (`S>140`). On a pale object it finds only the most saturated
patch: YellowToast read 42–49 px at the default and 89–98 px at `S>90`, where the overlay
confirmed the whole loaf. **Sweep `--obj-min-saturation` and look at the overlay PNG before
believing a FAIL** — and before believing a PASS.

Also aim each camera at a point **between the board and the object**, with headroom above the
object for the rig. See `OPERATOR_GUIDE.md` Step 1.

### Check the rig is visible in POKE POSITION, not just the object

`check_aim.py` grades the board and the object. It cannot tell you whether the *rig's* tags
will still be in frame when its tip is on the object — and they sit ~142 mm above the contact
point, so a camera can pass every aim check and lose the rig on every poke.

The modelled headroom (`logs/20261109/aim_headroom.py`) is a screen, not a measurement, and it
is conservative: it flagged YellowPuff at 116.8 mm and BrownSandwich at 96.8 mm against a
142 mm lever arm, and **both shipped fine**. So measure it instead — hold the rig in poke
position and count what each camera actually decodes:

```bash
python3 scripts/rig_tracking/place_object_preview.py --save-dir logs/<DATE> --label rigtest
# operator holds the tip on the object, presses 's' then 'q'
```

Then count decoded rig tags per camera from the saved stills. **What matters is ≥2 tags in
≥2 cameras** — joint multi-tag PnP needs 2 tags per camera to escape the planar flip, and
triangulation needs 2 cameras. Also read each tag's **frame margin**: BrownSandwich's third
camera decoded 2 tags at a **3 px** margin, which works but leaves no tolerance for tube tilt.

**Do this before the scan.** Sliding the object is free; after the object is glued and the
scene scanned, it is not.

### Locating the object's centre — resolve candidates by PROJECTION

Stages 2 and 4 need the object's world centre. `scripts/scene_mesh/locate_object_center.py`
does this; **give it `--from-depth-session`**. Clustering the registered *scan* yields several
plausible blobs (BrownSandwich gave three with credible heights) and on a small object can
fail outright — CheeseBlock's scan was sparse enough that DBSCAN needed eps = 8 mm to connect
anything, which bridged the 70 mm block into a 124 × 242 mm cluster, while eps ≤ 3 mm found
nothing. Depth is ~5× denser there and takes no part in the board-corner fit.

Even on depth, **the largest cluster was the frame rails** (481 × 504 mm), with the object
4th by point count.

**Do not pick by shape, and do not take the largest.** Pass `--check-aim-stills DIR LABEL` to
project each candidate into all three cameras and compare against the
object bbox `check_aim.py` already found — the right one lands inside the bbox in every view
and the others project off-frame. On CheeseBlock the object scored **3/3 in-bbox and every
rival 0/3**. That is a decisive test costing one short script.

---

## Stage 1 — Camera↔camera extrinsics (~15 min)

The rig is the calibration target. Wave it slowly through the whole working volume for ~4 min,
**keeping ≥2 of its 3 tags visible to each camera** — a single tag cannot resolve the planar
flip, and that ambiguity contaminated every early round of this project.

```bash
cd scripts/rig_tracking
python3 rig_fusion_live.py --record --output rig_wave_<DATE>        # Ctrl+C after ~4 min
```

Use `rig_fusion_live.py`, **not** `multi_cam_rig_pose.py`: it stores raw corner detections, so
extrinsics can be re-derived offline under any rig model instead of being baked in live.

```bash
python3 offline_extrinsic_samples.py \
    --session data/rig_wave_<DATE> \
    --output data/pairwise_extrinsic_samples_<DATE>.jsonl

python3 compute_extrinsics.py \
    --input data/pairwise_extrinsic_samples_<DATE>.jsonl \
    --drop-ambiguous --max-reproj-err-px 5.0 \
    --output data/fitted_extrinsics_<DATE>.json

cd ../.. && python3 scripts/rig_tracking/pose_graph_extrinsics.py \
    --input scripts/rig_tracking/data/fitted_extrinsics_<DATE>.json \
    --output scripts/rig_tracking/data/fitted_extrinsics_<DATE>_loopfix.json
```

Promote, keeping a backup — the live recorder reads `data/fitted_extrinsics.json`:

```bash
cd scripts/rig_tracking/data
cp fitted_extrinsics.json fitted_extrinsics_pre_<DATE>.json
cp fitted_extrinsics_<DATE>_loopfix.json fitted_extrinsics.json
```

**The rig model used to FIT must be the one used to SOLVE.** `offline_extrinsic_samples.py`
once hardcoded `--tangential-offset-mm` to 0.0 while `rig_fusion_live.py` stamped
`rig_geometry`'s 2.4 mm into every recording; fixed 2026-11-20 so the default defers to
`rig_geometry`, but **check the printed `rig model:` line** — it should read
`tangential offset 2.400 mm`. At 0.0 the BrownBird wave closed at 6.2 mm (over gate) against
0.7 mm at 2.4 mm, with depth agreement 7.5 mm/68.1 % vs 3.9 mm/88.5 % (Known Issue 31).

**Establish `compare_aim`'s noise floor before trusting its verdict** — its 2.0 px limit is
~15× looser than this hardware achieves. Run `check_aim` twice back to back and compare today
against today; the floor is 0.00–0.12 px median. A 1 px reading is a real, if small, change
(Known Issue 32).

**Gate:** loop closure **before** redistribution < ~6 mm. c11 reference: **3.8 mm / 0.35°** from
2066 samples (740/727/599 per pair), 3–11 outliers rejected per pair. Loop closure is pure
self-consistency of the three pairwise fits — no board, no object — so it is the cleanest early
signal that the rig model is right.

Optional QC: `extrinsics_consistency_probe.py` (≤ ~5 px median on rig tags — do NOT use the
board, single-tag planar PnP on it is the ambiguous case), `rig_center_spread.py`.

---

## Stage 2 — Scan, registration, table plane (~20 min)

### 2a. Polycam scan

Scan the object **and the whole marker board** in one pass; the board is how the scan gets
registered. Export OBJ + MTL + textures into `data/meshes/<DATE>_<Object>_<NN>/`.

**Do this before Stage 1 if possible** — walking around with a phone risks bumping a pole.

Technique matters more than anything else in this stage; `OPERATOR_GUIDE.md` Step 2 has the
full version. The short form: **slow** (~2–3 s per step), **even distance** (pick a radius and
hold it), **equal density in every direction** (a full circle, then a second at a different
height), extra passes on undersides, and no hovering over the board — hovering blurs the tags.

A uniformly short scan is harmless, because the registration absorbs one global scale exactly.
**Unequal density between directions is what it cannot absorb.** Judge the scan by the board
geometry 2c prints:

| | a good scan (YellowToast `_02`) | a poor one (`_01`) |
|---|---|---|
| tag edge vs calipered 64.0 mm | 62.6–64.0 (~1 % short) | 60.3 (5.6 % short) |
| alignment `s` | 1.0089 | 1.0554 |
| template vs independent depth | **0.5 mm** | 4.5 mm |

There is a real tradeoff: on 2026-11-02 the object-faithful re-scan smeared two board tags
down to a 3-of-4 decode. **Three tags is geometrically safe**, so prefer the object-faithful
scan — but try for both.

### 2b. Static registration capture

```bash
cd scripts/rig_tracking
python3 rig_fusion_live.py --record --enable-depth --output static_registration_<DATE>
```

~20 s, scene static, all three cameras seeing the board, rig out of the way. Ctrl+C.

### 2c. Board corners in the scan

```bash
~/.sam2_venv/bin/python scripts/scene_mesh/detect_board_corners_3d.py \
    --mesh data/meshes/<SCAN_DIR>/<scan>.obj \
    --expect-tag-ids 10 11 12 13 \
    --output picked_corners_<DATE>.json \
    --debug-dir logs/<DATE>/scan
```

Tag IDs come from the decoded 36h11 payload, never from reading printed labels off the scan
texture. A 36h11 code does not decode when mirrored, so a clean 4-of-4 decode is positive
evidence the orthophoto is not reflected. If a tag only decodes at error-correction rates that
also invent false IDs, **drop it** — a fabricated ID produces a mirrored registration. Three
tags is geometrically safe.

If a tag the coarse pass found goes missing in the refine pass, that is the threshold ladder
being capped by image size — fixed 2026-11-02 by a second, marker-sized detection stage, so it
should now recover on its own. If it still does not, pass only the tags that do decode.

This step also prints the board geometry measured **in the scan**, which is a free scale check:
compare the centre distances against the true 84 / 124 / 149.77 mm. c11 reference (scan `_04`):
84.1 / 121.3 / 147.4 — i.e. ~2–4 % short in the long direction. Polycam scans are anisotropic;
a similarity fit can only apply one scale, so expect residual.

### 2d. Register

```bash
~/.sam2_venv/bin/python scripts/scene_mesh/mesh_align.py coarse \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --picked picked_corners_<DATE>.json \
    --mesh data/meshes/<SCAN_DIR>/<scan>.obj \
    --output mesh_alignment_<DATE>.json \
    --output-mesh data/meshes/<DATE>_world.obj
```

`manual_tag_ids` comes from the picked-corners file, bypassing the mirror-ambiguous auto-search
— this is the fix for the 2026-08-25 flip that cost a day. The `fine` ICP stage is deliberately
not run.

### 2e. Flip check

```bash
~/.sam2_venv/bin/python scripts/scene_mesh/check_registration_flip.py \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --mesh data/meshes/<SCAN_DIR>/<scan>.obj \
    --output logs/<DATE>/registration_flip_check.json
```

The registration metrics **cannot** see a mirror flip; only the signed-distance arm can. Its
landmark arm expects the camera poles to appear in the scan and will fail if you scanned low —
that is not a flip. In that case confirm with: signed-distance PASS, 4-of-4 tag decode, and the
object's centre expressed **in the board frame** having the same signs as a previous
registration (a flip reverses a sign and moves it hundreds of mm).

### 2f. Table plane

The board is paper lying flat on the desktop, so its plane is the table.

```python
jp = json.load(open('mesh_alignment_<DATE>.json'))['joint_grid_pose']
R, t = np.array(jp['R']), np.array(jp['t']).ravel()
n = R[:, 2] / np.linalg.norm(R[:, 2]); d = -float(n @ t)
if d < 0: n, d = -n, -d
json.dump({'point': t.tolist(), 'normal': n.tolist(), 'd': d,
           'convention': 'n . x + d = 0, unit normal, world frame, meters'},
          open('logs/<DATE>/table_plane.json', 'w'), indent=2)
```

**Gates:** registered tabletop lands within ~1 mm of the board plane (c11: **+0.06 mm**;
YellowToast `_02`: −0.25 mm); world scale from `board_scale_check.py` near 1.000 (c11:
**k = 1.0056**; YellowToast: 1.0043).

Run them in one command, which also does the mirror check:

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage2_registration_gate.py \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --world-mesh data/meshes/<DATE>_world.obj \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --table-plane logs/<DATE>/table_plane.json \
    --board-scale logs/<DATE>/board_scale.json \
    --object-center <X> <Y> <Z> --output logs/<DATE>/stage2_gate.json
```

**Measure the tabletop by its dominant histogram mode, not by averaging a box.** Selecting
"within 25 mm of the plane inside a 0.26 m box around the board" pulls in the aluminium frame
rails — that read +1.87 mm with a 4.6–8.5 mm std where the modal estimator read +0.10 mm on
the same data. A large spread on what should be a flat surface is the tell that the selection
is contaminated, not that the table is rough.

**If the 200 mm and 300 mm radii disagree, suspect the ESTIMATOR, not the data.** They are
nested selections of the same points, so they cannot both be right. On BrownSandwich they read
−16.6 mm and +0.3 mm because the scan contained Polycam geometry 16–22 mm *below* the real
desk (26 % of the cloud; depth saw **0 of 579,188** points there) which won the densest
histogram bin by two counts. `modal_surface` now takes the most *concentrated* of comparably
dense peaks, which is what "largest **flat** population" always meant. Generalising: a scan
can contain a surface that does not exist, and **depth is the cheap way to ask whether it
does** — it is an independent sensor looking at the same place.

```bash
~/.sam2_venv/bin/python scripts/rig_tracking/board_scale_check.py \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --label "<DATE>" --output logs/<DATE>/board_scale.json
```

`k` is the single most valuable number in the whole pipeline: it compares the reconstruction
against a calipered physical ruler and is the only thing that catches a uniformly mis-scaled
world, which every self-consistent check will happily pass.

---

## Stage 3 — Height gate (~10 min). **Do not skip.**

This is the gate `c10_poke_v1` never had. A difference of two recordings cancels the lever arm,
the table plane and the registration, isolating vertical scale alone.

Mark an X on tape on the bare table. Have a calipered block (30–60 mm). One take:

| time | action |
|---|---|
| 0–15 s | tip on the X, bare table, hold still |
| 15–25 s | lift, slide the block under, its mark on the X |
| 25–40 s | tip on the block, same spot, hold still |
| 40–50 s | lift, remove block |
| 50–65 s | tip back on the X, hold still |

```bash
cd scripts/rig_tracking
python3 rig_fusion_live.py --record --output riser_<DATE>      # Ctrl+C at 70 s

cd ../.. && ~/.sam2_venv/bin/python scripts/rig_tracking/riser_height_audit.py \
    --session scripts/rig_tracking/data/riser_<DATE> \
    --reference-session scripts/rig_tracking/data/static_registration_<DATE> \
    --table-plane logs/<DATE>/table_plane.json \
    --thickness-mm <T> \
    --output logs/<DATE>/riser_<T>mm.json
```

Hold the tube **vertical**, brace both elbows on the table, and make the block land in the same
place every time (tape guides on the table, crosshair on the block). The protocol is the hard
part: the 2026-10-11 attempts failed with 12° orientation mismatches and 86 mm of tip wander.

**Gate:** `rise_mm` within ~2 mm of the block thickness. c11 reference: **34.605 mm against a
calipered 34.0 mm block**, the two table holds agreeing to 0.49 mm. The audit's hold-quality
gates (rotation spread ≤3°, between-hold horizontal ≤5 mm) are hand-held limits and have never
formally passed; the measurement can still be accepted, but record that they did not.

**If the rise is ~0.9×T, stop. There is a scale error in the rig-pose chain.**

---

## Stage 4 — Object template (~15 min)

The template is the deformable object's geometry in world coordinates, plus the anchor region
where it is glued down.

Find the object centre. Blob-hunting the whole scan picks up frame rails and laptops; if a
previous template exists for the same glued object, express its centre in the **board frame**
and re-apply under the new board pose — the board relationship is invariant.

```bash
~/.sam2_venv/bin/python scripts/scene_mesh/segment_plush.py \
    --mesh data/meshes/<DATE>_world.obj \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --center <X> <Y> <Z> --radius 0.105 \
    --output data/meshes/<SCAN_DIR>/plush_fused.obj

~/.sam2_venv/bin/python scripts/scene_mesh/complete_bottom.py \
    --mesh data/meshes/<SCAN_DIR>/plush_fused.obj \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --output data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --observed-surface-output data/meshes/<SCAN_DIR>/plush_template_world_observed_surface.npy

~/.sam2_venv/bin/python scripts/scene_mesh/mark_anchor_region.py \
    --mesh data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --observed-surface data/meshes/<SCAN_DIR>/plush_template_world_observed_surface.npy \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --output data/meshes/<SCAN_DIR>/anchor_region.json
```

Check the crop: the reported footprint diameter should match the object, not the `--radius`
cap. c11 reference: 20.1 cm footprint, 2438 verts (2191 observed + 247 synthesized), 256 anchors.

**Sweep `--radius` and take the value where the footprint stops growing.** The footprint
should plateau at the object's own size; while it still tracks the radius you are cropping in
tabletop. BrownSandwich read 13.0 / 13.2 / 13.7 / 15.6 cm at radii 0.060 / 0.070 / 0.075 /
0.085, so 0.070 was right. Compare the plateau against the **diagonal** of the operator's
width × length, not against either side alone — the reported "footprint diameter" is a max
extent, so a 100 × 97 mm object should read ~13.9 cm, not ~10 cm.

**Gate — the one that caught an 11 mm scan error:** the template's height above the table must
match a ruler held against the real object, **and** the depth sensor. c10's scan read 87.7 mm
for an object that measured ~99 mm, and that 11 mm, not any tracking error, is what made c10's
tracks appear to float.

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage4_template_gate.py \
    --template data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --table-plane logs/<DATE>/table_plane.json \
    --ruler-height-mm <H> --ruler-length-mm <L> --ruler-width-mm <W> \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --output logs/<DATE>/stage4_gate.json
```

**The convention is the raw max**, pinned by reproducing c11's published 99.5 mm — the
candidate estimators differ by 5.6 mm on a ragged mesh, which is enough to flip the verdict,
so the convention must not be chosen after seeing the answer. References: c11 **1.005**;
YellowToast `_01` **1.101 (FAIL)**, `_02` 1.051.

**Template vs depth is the tighter check** and the one to trust: depth took no part in
building the template. YellowToast `_02` agrees with it to **0.5 mm** while reading 4 mm above
the ruler — which is a different situation from a scan error, and the gate distinguishes them:

| symptom | meaning |
|---|---|
| disagrees with the ruler **and** with depth | the scan is wrong — re-scan |
| agrees with depth, both differ from the ruler | suspect the ruler's definition |
| agrees with the ruler, **depth is the outlier** | suspect the *comparison* — see below |
| large max-vs-modal spread | ragged top from a low-texture surface |

**The depth arm compares `max` to `max` across wildly different sample counts, and fails good
data** (Known Issue 27, open). BrownSandwich compared **386 template vertices against 234,328
depth points** and read a 4.1 mm gap against a 3 mm limit, while every matched statistic
passed — pointwise median over the top face **+1.48 mm**, modal top 2.2 mm, p99 2.5 mm. The
far tail of a 234k-point stereo cloud is not the same statistic as the max of a 386-vertex
mesh, however they are spelled.

Before believing a failure of this arm, compute a matched statistic. Before dismissing one,
rule out the benign explanations with numbers rather than plausibility:

| question | how BrownSandwich answered it |
|---|---|
| is it just a sampling tail? | no — **38 %** of the object's depth cloud sat above the template max |
| is depth globally biased up? | no — it read the **table** at −0.97 mm in the same session |
| is it the stereo edge over-read? | no — the gap was **uniform** across the face (+2.03 → +1.21 mm from the axis outward), not rim-concentrated |

**Ruler definition matters.** On YellowToast the operator measured the *base footprint*
(94 × 55.5 mm) while both reconstructions and depth read the *widest cross-section*
(102–107 mm). Record which was measured; an object that bulges has two different widths.

**On a square footprint, use the min-area rectangle, not the principal-axis extent.**
`trimmed_extent`'s PCA axes are degenerate when the two principal variances are equal, so a
square reads up to √2 too large. CheeseBlock's 70 mm cube reported **87.2 × 81.3 mm against a
70 mm ruler** that way, and **69.4 × 64.6 mm** by minimum-area rectangle on the same vertices
— the axis-aligned extent predicted for a 70 mm square at its measured −73.8° is 86.7 mm, so
the arm was reporting rotation, not size (Known Issue 29). The gate now prints both; compare
the **rect** line against a ruler laid on the object's faces.

Compare like with like: apply the **same trim to both sides**. A 1 %-trimmed depth statistic
against an untrimmed template statistic overstated an error roughly threefold.

Also write a **mesh-frame** copy for `dataset_export.py`, which re-applies the alignment
(Known Issue 11 — passing the world-frame template double-transforms it):

```bash
~/.sam2_venv/bin/python scripts/scene_mesh/export_mesh_frame_template.py \
    --world-mesh data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --output data/meshes/<SCAN_DIR>/plush_template_meshframe.obj
```

It rotates `vn` without translating or scaling it, passes `f`/`vt` through untouched, and
prints a round-trip residual (1e-6 mm is what a correct run looks like).

---

## Stage 5 — Poke capture (~20 min)

```bash
cd scripts/tactile_sensor && ./run_tactile.sh --restart --label <OBJ>
```

`--restart` **always**, not only when it looks dead. `xela_server` has no websocket retry and a
stale one silently cost the C9 session its tracking twice.

`--label` names this session's log (`logs/<DATE>/<OBJ>_run_tactile.log`). It matters for the
same reason every other artifact carries an object prefix, and the failure here is active
rather than cosmetic: `xela_server` prints ~10 TIMER lines a second for the whole session, so
a `run_tactile.sh` left running from the **previous** object keeps writing into that object's
log while you capture a new one. On 2026-11-09 BrownSandwich's server was still appending to
`logs/20261109/bs_run_tactile.log` throughout the CheeseBlock capture, and stopped only when a
later `--restart` killed it.

```bash
cd scripts/rig_tracking
python3 rig_fusion_live.py --record --output <OBJ>_poke_<DATE>
```

Protocol: **45 s still, off the object** (the force baseline the exporter needs), then 5 pokes —
approach, press, hold ~3 s, release, pause ~3 s. Press straight down; keep the tube as vertical
as possible so ≥2 cameras keep ≥2 tags. Ctrl+C.

Then — **mandatory** — re-solve the poses jointly. The live recorder stores single-tag poses:

```bash
cd ../.. && ~/.sam2_venv/bin/python scripts/rig_tracking/refuse_session_poses.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> --write
```

**Gates:** clean force runs matching the operator's count; ≥ 45 s baseline; rig pose on >90 %
of **poke-hold** frames; **in-hold** joint axis scatter p90 < ~8°. One command:

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage5_capture_gate.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --expect-pokes <N> --output logs/<DATE>/stage5_gate.json \
    --plot logs/<DATE>/force_trace.png
```

It also derives and prints the `--contact-threshold` and `--contact-max-distance` for Stage 6.

c11: 1149 frames / 125.3 s, peak 0.958 N vs 0.013 N baseline, 1060/1149 poses, scatter p90
**58.9° → 5.97°**. YellowToast: 1486 frames / 160.2 s, 1397/1486 poses (94.0 %).

**Both the pose rate and the scatter are scored IN-HOLD, and for the same reason.** A
session-wide pose rate counts the 45–60 s force baseline, where the rig is parked off the
object and whose frames `--trim-leading-still` discards before anything is tracked.
CheeseBlock take 1 (2026-11-09) FAILED this arm at **78.6 %** session-wide while solving
**465/465** poke-hold frames — every frame of all five pokes — and take 2, recorded minutes
later, passed session-wide at 97.5 % on the same quality of poke data. Fixed 2026-11-09 and
re-pinned against all six shipped takes, every one of which is **100 % in-hold**, with no
verdict moved (Known Issue 28). The gate prints both; read the in-hold line.

**Read the in-hold scatter, not the session-wide figure.** Session-wide also counts the
operator repositioning the tube between pokes: YellowToast read 8.10° session-wide against an
8° gate while the same poses scored **2.25–3.19°** within the holds. Single-tag poses in those
same holds scored 27.5–35.7°, which is why the joint re-fusion is mandatory.

---

## Stage 6 — Tracking (~30 min, GPU)

```bash
mkdir -p data/<OBJ>_tracking_<DATE>

~/.sam2_venv/bin/python scripts/sparse_tracking/sample_candidates.py \
    --mesh data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --observed-surface data/meshes/<SCAN_DIR>/plush_template_world_observed_surface.npy \
    --num-points 400 --output data/<OBJ>_tracking_<DATE>/sample_points.h5

~/.sam2_venv/bin/python scripts/sparse_tracking/project_candidates.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --mesh data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --sample-points data/<OBJ>_tracking_<DATE>/sample_points.h5 \
    --unreliable-weight 1.0

~/.sam2_venv/bin/python scripts/sparse_tracking/run_cotracker.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --sample-points data/<OBJ>_tracking_<DATE>/sample_points.h5 \
    --trim-leading-still 3.0 --first-contact-s <FIRST_CONTACT_S> \
    --output data/<OBJ>_tracking_<DATE>/tracks_all_candidates.h5

~/.sam2_venv/bin/python scripts/sparse_tracking/triangulate_and_validate.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --tracks data/<OBJ>_tracking_<DATE>/tracks_all_candidates.h5 \
    --sample-points data/<OBJ>_tracking_<DATE>/sample_points.h5 \
    --output data/<OBJ>_tracking_<DATE>/tracks_triangulated.h5
```

`--unreliable-weight 1.0` disables a legacy 0.2 penalty on `145522066514` that no longer
reflects reality. Check the printed per-camera visibility is balanced before accepting it.

`--trim-leading-still 3.0` cuts the opening hold-still window — the force baseline, which
carries no deformation and is 40 % of a typical take — keeping 3 s of lead-in so the approach
phase stays visible. **Frames between pokes are never trimmed.** It finds the *longest* still
run and then the rig's departure from it; a first-run rule ends the hold early on any hand
twitch. YellowToast: hold ends frame 569 (61.6 s), tracking starts 541, 945/1486 frames, 8.6 s
of approach before first contact.

**`--first-contact-s` is mandatory in practice** — take it from `stage5_capture_gate.py`'s
`first contact at …` line. The stillness heuristic assumes the opening hold is the steadiest
stretch of the take, and that is false whenever the operator holds the rig *in the air* for the
baseline: unsupported, it never settles within the 5 mm tolerance, while every poke hold has the
tip *braced* against the object and is rock steady. On YellowPuff (2026-11-09) the only still
runs in the whole session were the five poke holds, the heuristic selected P3, and the trim
would have discarded P1–P3. `--first-contact-s` bounds the search so no post-contact hold is
eligible, and supplies the cut point directly when no baseline hold is detectable; the run also
hard-errors if the computed start lands at or after first contact. **Always read the printed
start frame against the poke windows before accepting a tracking run** (Known Issue 23).

**Both branches are normal, and you will see both.** On BrownSandwich take 1 the tracker
printed *"No hold-still window detected before first contact (a rig held in the air never
settles within tolerance); cutting from the measured contact frame instead"* and started at
frame 555 against first contact 583; take 2, recorded minutes later by the same operator, **did**
have a detectable hold (ends frame 407) and started at 379. Neither is a fault. The only thing
to verify is the printed start frame against the first poke window.

**Do not run `run_cotracker.py` concurrently with `render_overlays.py`.** Each peaks around
5–6 GB of host RAM and on this 15 GB laptop the kernel OOM-killed the tracker with no traceback
and no output — indistinguishable from a hang. `dmesg -T | grep -i "killed process"`
(Known Issue 24).

**`dataset_export.py` must run before `score_motion.py`**, which reads the session's
`dataset.json`. Note `--mesh` is the **mesh-frame** template:

```bash
~/.sam2_venv/bin/python scripts/multimodal_sync/dataset_export.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --mesh data/meshes/<SCAN_DIR>/plush_template_meshframe.obj \
    --geometry-config scripts/rig_tracking/config/<PROFILE>.json \
    --pose-field rig_pose_joint --tactile-field derive \
    --baseline-duration 45.0 --contact-threshold <THR> \
    --contact-max-distance 0.04
```

`<THR>` comes from `stage5_capture_gate.py`, which sweeps the take's own force trace and takes
the middle of the band where the poke count and boundaries are stable. c11: anything in
0.15–0.40 N gave the same five pokes, so 0.3 N. YellowToast: 0.07–0.14 N gave the same three,
so 0.11 N. The k-sigma default flagged 63 % / 52 % of frames respectively.

**`--contact-max-distance 0.04` additionally requires the tip to be near the template.** Force
alone cannot tell pressing the object from setting the tip on the table beside it: on
YellowToast v1 the session's *largest* force (0.726 N) was a set-down ~150 mm from the object,
and the contact-above-table audit passes such an event happily, because a tabletop is above
the table. Genuine pokes scored 13–27 mm, the set-down 129–131 mm; 30–60 mm all behave
identically. Off by default, so older exports keep their semantics.

```bash
cp data/meshes/<SCAN_DIR>/anchor_region.json data/<OBJ>_tracking_<DATE>/

MPLCONFIGDIR=$PWD/logs/<DATE>/matplotlib ~/.sam2_venv/bin/python scripts/sparse_tracking/score_motion.py \
    --tracks data/<OBJ>_tracking_<DATE>/tracks_triangulated.h5 \
    --sample-points data/<OBJ>_tracking_<DATE>/sample_points.h5 \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --mesh data/meshes/<SCAN_DIR>/plush_template_world.obj \
    --anchor-region data/<OBJ>_tracking_<DATE>/anchor_region.json \
    --output data/<OBJ>_tracking_<DATE>/motion_scores.h5 \
    --plot logs/<DATE>/motion_scores.png

~/.sam2_venv/bin/python scripts/sparse_tracking/select_final_points.py \
    --tracks data/<OBJ>_tracking_<DATE>/tracks_triangulated.h5 \
    --motion-scores data/<OBJ>_tracking_<DATE>/motion_scores.h5 \
    --sample-points data/<OBJ>_tracking_<DATE>/sample_points.h5 \
    --output data/<OBJ>_tracking_<DATE>/tracks_selected_100.h5

~/.sam2_venv/bin/python scripts/sparse_tracking/render_overlays.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --tracks data/<OBJ>_tracking_<DATE>/tracks_selected_100.h5 \
    --output-dir logs/<DATE> --prefix step10_<OBJ>
```

**Gates:** triangulation reprojection < ~0.5 px/camera (c11: **0.25 / 0.30 / 0.25**); at-rest
tracks within ~3 mm of the template (c11: **2.33 mm**). `render_overlays`' HSV readout is
calibration-independent and should show tracked points on saturated object pixels.

---

## Stage 7 — Package, verify, audit (~20 min)

`build_package.py` takes `scene/` from `--mesh-dir`. **That directory must be in the same world
as the session** — it needs `plush_template_world.obj`,
`plush_template_world_observed_surface.npy` and `anchor_region.json`.

```bash
~/.sam2_venv/bin/python scripts/sparse_tracking/build_package.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --output data/packages/<OBJ>_poke_v1 \
    --tracking-dir data/<OBJ>_tracking_<DATE> \
    --mesh-dir data/meshes/<SCAN_DIR> \
    --overlay-dir logs/<DATE> --overlay-prefix step10_<OBJ> \
    --extra-caveats data/packages/<OBJ>_poke_v1_caveats.md

~/.sam2_venv/bin/python scripts/sparse_tracking/verify_package.py \
    --package data/packages/<OBJ>_poke_v1
```

### The physical audit — the step that actually catches defects

`verify_package` is structural: it checks the shipped files against each other and the README.
It cannot tell whether the result is physically possible, and `c10_poke_v1` passed it 26/26
while being unusable. **This is the acceptance.**

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage7_audit.py \
    --package data/packages/<OBJ>_poke_v1 \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --pokes logs/<DATE>/stage5_gate.json \
    --output logs/<DATE>/stage7_audit.json
```

**Gates:**

| check | threshold | c11 | YellowToast v2 | BrownSandwich take1/2 |
|---|---|---|---|---|
| contact points above the table | ≥ 99 % | 100 % (median +7.6 mm) | 100 % (median +44.7 mm) | 100 % / 100 % |
| contact points within 60 mm of the template | ≥ 99 % | — | 100 % | 100 % / 100 % |
| **contact points inside the object envelope** | ≥ 95 % | 100 % | 100 % | **97.5 % / 98.2 %** |
| tracked points inside the object silhouette | ≥ 95 % | 98.8–100 % | 97.3–98.6 % | 100 % / 100 % |
| saturation vs the **table** | ≥ 1.3× | 1.39–1.70 | 1.75–2.62 | 4.39–6.53 / 3.79–7.00 |

"Above the table" is weak on its own — a tip resting on the *tabletop* is also above the
table, which is how a force-only `contact_flag` shipped a set-down in YellowToast v1. The
near-the-template check is what catches it: v1 scored **93.1 %** and failed, v2 100 %.

**The envelope check is the sign-free penetration measure** (added 2026-11-09): the fraction
of contact points inside the object's own height range **and** its p95 footprint radius. Those
two quantities have no inside/outside blind spot, which is exactly what a signed distance
against a non-watertight template does have. It is also a second, independent way to catch a
tabletop set-down — a set-down is above the table and at a plausible height for a short
object, and only the *radius* arm rejects it.

### Standing rule: a contact point below the template surface is EXPECTED

**The objects are deformable and the template is the *static* scan, so the pressed-in surface
is not represented in it. A tip that falls under the template surface during a poke is correct
behaviour, for every object in this programme — not a defect.** The acceptance criterion is
that contact points stay **above the tabletop plane**. (Settled by the operator 2026-11-09;
"above the tabletop" is the measured form of the rule, and it is what `stage7_audit.py` scores.)

Two consequences for reading the audit, both found on YellowPuff 2026-11-09 and both applying
to **every** session including the accepted deliveries:

* **The unscored "indentation" line's sign is unreliable.** It uses Open3D's
  `compute_signed_distance` against `plush_template_world.obj`, which is **not watertight** —
  `is_watertight()` is False for `c11_poke_v1`, `YellowToast_poke_v2`, both YellowPuff takes and
  both BrownSandwich takes, i.e. every package shipped so far.
  The sign is only defined on a watertight mesh. On YellowPuff it reported the tip 25 mm
  *outside* the object when the tip was in fact 7.7 mm from the dome's axis at 37 mm height, well
  inside a dome spanning 0–77.8 mm. **Judge penetration from the tip's height above the table
  plane and its radial distance from the object's axis.** A nearest-neighbour distance to a depth
  *surface* cloud has the identical blind spot — same value inside or outside, so it corroborates
  nothing.

  **The audit now does this for you** (2026-11-09): it scores the envelope check above, calls
  `is_watertight()` and **prints the precondition on every run**, and tags the indentation
  block `SIGN UNRELIABLE` when the template is open. Read the magnitudes, ignore the sign, take
  penetration from the envelope line. Re-scored retrospectively, c11, YellowToast v2 and both
  YellowPuff takes are **100 % inside the envelope** — which directly contradicts the signed
  distance that started this.
* **"Contact points within 60 mm of the template" is tautological** whenever
  `--contact-max-distance 0.04` was used: `contact_flag` only fires within 40 mm, so the check
  cannot fail and the reported maximum *is* the cap. It is meaningful only against a force-only
  `contact_flag` — which is exactly the case it was written for (YellowToast v1's set-down).

**Indentation should order by compliance, not by force.** Pokes at different spots *should*
give more depth at less force on a softer region. Correct for the template's own local error
first — the template surface is itself a reconstruction, so a tip on the real surface already
reads as "inside" a template sitting proud of it; depth measured the real surface during the
static capture, so the correction is a measurement. c11: 0.4–8.7 mm. YellowToast v2:
10.4–12.8 mm raw, **8.9–12.6 mm corrected**, implying ~15–35 N/m — soft, and flagged in its
caveats as explained-but-unverified.

**`verify_package` reporting 25/26 is normal.** The failing check divides saturation by the
frame-wide mean, which includes the object (Known Issue 16a); `c11_poke_v1` fails it too. The
audit measures the same thing against the table instead. Absolute saturation is also not
comparable across frames — the white balance drifts over the opening seconds — so compare
ratios within one frame.

### HTML visualisation

Build an export session first — `rig_pose = rig_pose_joint`, and **delete** `tactile_pose`
(never null it; see Known Issue 13). The helper asserts both:

```bash
~/.sam2_venv/bin/python scripts/multimodal_sync/make_export_session.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --output  scripts/rig_tracking/data/<OBJ>_poke_<DATE>_export
```

```bash
~/.sam2_venv/bin/python scripts/multimodal_sync/scene_export_threejs.py \
    scripts/rig_tracking/data/<OBJ>_poke_<DATE>_export \
    --extrinsics scripts/rig_tracking/data/fitted_extrinsics_<DATE>_loopfix.json \
    --geometry-config scripts/rig_tracking/config/<PROFILE>.json \
    --object-mesh data/meshes/<SCAN_DIR>/<scan>.obj \
    --mesh-alignment mesh_alignment_<DATE>.json \
    --rig-mesh 3Dprinting/april_tags_support.stl \
    --cap-mesh 3Dprinting/force_sensor_cap.stl \
    --tracks data/<OBJ>_tracking_<DATE>/tracks_selected_100.h5 \
    --dataset scripts/rig_tracking/data/<OBJ>_poke_<DATE>/dataset.json \
    --pose-source raw \
    --output logs/<DATE>/<OBJ>_tracking.html
```

Verify the layers are populated — count frames with `tactile_point`, `force_vector` and
`contact_flag` in `SCENE_DATA`. If tactile points are 0, you nulled `tactile_pose`.

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage7_html_layers.py \
    --html take1=logs/<DATE>/<OBJ>_tracking.html \
    --html take2=logs/<DATE>/<OBJ>_take2_tracking.html \
    --output logs/<DATE>/<obj>_html_layer_counts.json
```

Exits non-zero on an empty layer. BrownBird reference: `rig_pose` and `tactile_point` equal
the posed-frame count (1575 / 1387) and `contact_flag` equals the exporter's flagged count
(615 / 623) — if those three do not reconcile with the Stage 5 and export numbers, something
dropped silently.

Tracked points **departing from the mesh during pokes is correct** — the mesh is the static
scan, the points move with the deforming object. At rest they should all sit on it.

---

## Reference numbers (both 2026-11-02)

`c11_poke_v1` is a gingerbread plush — saturated, well-textured, easy to scan.
`YellowToast_poke_v2` is a pale bread loaf — small, low-contrast, a hard case, and the one
that exposed most of the gaps now closed above. Both were delivered and used.

| stage | metric | c11 | YellowToast v2 |
|---|---|---|---|
| 1 | extrinsics loop closure | 3.8 mm / 0.35° | reused (≤0.56 px drift) |
| 2 | world scale k | 1.0056 | 1.0043 |
| 2 | tabletop vs board plane | +0.06 mm | −0.25 mm |
| 2 | board joint-grid reprojection | 3.32 px | 3.31 px |
| 2 | alignment `s` | — | 1.0089 |
| 3 | riser rise vs calipered 34.0 mm | 34.605 mm | not run |
| 4 | template height vs ruler (max) | 99.5 vs ~99 (1.005) | 84.3 vs 80.2 (1.051) |
| 4 | template vs independent depth | — | **0.5 mm** |
| 5 | pokes / baseline | 5 / ≥45 s | 3 / 67.1 s |
| 5 | rig pose solved | 1060/1149 | 1397/1486 (94.0 %) |
| 5 | axis scatter p90 (in-hold) | 5.97° | 2.25–3.19° |
| 5 | contact threshold | 0.3 N (0.15–0.40 band) | 0.11 N (0.07–0.14 band) |
| 6 | triangulation reprojection | 0.25 / 0.30 / 0.25 px | 0.36 / 0.39 / 0.36 px |
| 6 | at-rest tracks vs template | 2.33 mm (nearest vertex) | 0.23 mm (nearest surface) |
| 6 | 3D-tracked points shipped | 85/100 | 66/100 |
| 7 | contact points above table | 100.0 % | 100.0 % |
| 7 | contact points near the template | — | 100.0 % |
| 7 | verify_package | 25/26 (Known Issue 16) | 25/26 (same check) |

YellowToast's higher reprojection and lower 3D-point count are both explained, not defects:
the trimmed video drops a long static baseline that triangulates trivially, and a small
box-like object gives each camera a different face, so two-camera overlap is poor.

---

## Per-stage gates

| script | stage | what it answers |
|---|---|---|
| `capture_gates/stage2_registration_gate.py` | 2 | is the scan in the right place, at the right size, not mirrored? |
| `capture_gates/stage4_template_gate.py` | 4 | does the template match the ruler and depth? |
| `capture_gates/stage5_capture_gate.py` | 5 | usable take? and what contact threshold does it imply? |
| `capture_gates/stage7_audit.py` | 7 | is the package physically possible? **the acceptance** |

Each prints PASS/FAIL with its reference numbers and exits non-zero on failure. Thresholds and
their provenance: `.claude/skills/capture-dataset/references/GATES.md`.

## Reusable diagnostics

| script | what it answers |
|---|---|
| `rig_tracking/board_scale_check.py` | is the reconstructed world the right absolute size? |
| `rig_tracking/riser_height_audit.py` | is the vertical scale right, independent of the lever arm? |
| `rig_tracking/marker_placement.py` | where is each marker centre, from measured dimensions |
| `rig_tracking/calibrate_marker_offset.py` | sweep the marker's down-slope offset against the board |
| `rig_tracking/calibrate_rig_radius.py` | self-consistent radius sweep (re-fits extrinsics each step) |
| `rig_tracking/offline_extrinsic_samples.py` | re-derive extrinsics from recorded corners, any rig model |
| `rig_tracking/extrinsics_consistency_probe.py` | cross-project camera-1 PnP into the others |
| `rig_tracking/rig_center_spread.py` | per-camera `rig_center` disagreement |
| `sparse_tracking/retriangulate_tracks.py` | rebuild 3D from stored 2D under a new camera model |
| `camera_calibration/adopt_factory_intrinsics.py` | replace stored intrinsics with per-unit factory values |
