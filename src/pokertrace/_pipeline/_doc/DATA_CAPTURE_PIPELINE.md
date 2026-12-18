# A Real-World Capture Pipeline for Deformable-Object Material Estimation

**Comprehensive internal reference, written 2026-11-11.**
Scope: everything in this workspace that turns a physical plush/foam object on a table into a
released, verified dataset package for the SubGauss subspace-Gaussian forward/inverse
simulation work. This document is deliberately long and complete — it is the source material a
paper-writing pass compresses, not the paper itself.

Primary source files: `CLAUDE.md` (hardware + Known Issues), `PIPELINE.md` (commands and
ordering), `OPERATOR_GUIDE.md` (physical technique), `.claude/skills/capture-dataset/references/GATES.md`
(every threshold with provenance), and `scripts/` itself — ≈46.6 kLOC of Python across 211
modules, of which 85 are test files holding 932 test functions.

---

## Table of contents

1. [What the pipeline produces](#1-what-the-pipeline-produces)
2. [High-level architecture](#2-high-level-architecture)
3. [Hardware](#3-hardware)
4. [Stage 0 — scene setup and aim verification](#4-stage-0--scene-setup-and-aim-verification)
5. [Stage 1 — camera↔camera extrinsics from the probe itself](#5-stage-1--cameracamera-extrinsics-from-the-probe-itself)
6. [Stage 2 — scan, world registration, table plane, absolute scale](#6-stage-2--scan-world-registration-table-plane-absolute-scale)
7. [Stage 3 — independent vertical-scale audit](#7-stage-3--independent-vertical-scale-audit)
8. [Stage 4 — object template and boundary conditions](#8-stage-4--object-template-and-boundary-conditions)
9. [Stage 5 — synchronized poke capture](#9-stage-5--synchronized-poke-capture)
10. [Stage 6 — sparse multi-view surface tracking](#10-stage-6--sparse-multi-view-surface-tracking)
11. [Stage 7 — packaging, verification, physical audit](#11-stage-7--packaging-verification-physical-audit)
12. [The released data format](#12-the-released-data-format)
13. [The five assets](#13-the-five-assets)
14. [Quality assurance: the gate system](#14-quality-assurance-the-gate-system)
15. [Challenges encountered and how they were solved](#15-challenges-encountered-and-how-they-were-solved)
16. [Cross-cutting methodology lessons](#16-cross-cutting-methodology-lessons)
17. [Known limitations and open issues](#17-known-limitations-and-open-issues)
18. [Appendix A — script index](#18-appendix-a--script-index)
19. [Appendix B — reference numbers](#19-appendix-b--reference-numbers)

---

## 1. What the pipeline produces

The target application is **inverse material estimation**: given observed deformation of a
real object under a known applied force, recover material parameters for a simulator. That
imposes requirements most 3D-capture pipelines do not have to meet:

| requirement | why | how this pipeline meets it |
|---|---|---|
| **metrically correct geometry** | a stiffness fit is a force-per-millimetre; a 5 % scale error is a 5 % modulus error | absolute scale checked against a calipered ruler (`k`), vertical scale checked against a calipered riser block |
| **a rest-shape template in the same frame as everything else** | the simulator needs an undeformed reference mesh | Polycam scan registered into the camera world frame by a fiducial board, similarity fit |
| **explicit Dirichlet boundary** | the object is glued down; without the glued region marked, a solve is unconstrained | `anchor_region.json` ships the bottom vertex set |
| **force in Newtons, in world coordinates, with sign stated** | sign conventions silently flip a fit | `force_on_object_world_calibrated`, baseline-subtracted, documented convention |
| **a contact point, not just a force magnitude** | where the load is applied determines the deformation field | tactile tip pose derived from the tracked rig pose through a measured lever arm |
| **dense-enough surface observations through time** | the residual that drives the fit | 100 sparse surface points tracked in 3 calibrated views |
| **honest uncertainty** | a wrong dataset that looks fine is worse than no dataset | every package ships a `CAVEATS.md` with measured gate numbers, including the arms that failed |

**The deliverable per take** is a ~130 MB self-describing package: three rectified videos,
calibration, a completed world-frame template mesh with anchor region and table plane, the
rig's pose and force per frame, and 100 tracked surface points with per-frame 3D positions,
visibility, confidence and reprojection error.

Five objects have been captured and released (§13), most of them as **two independent takes on
one scene**, giving 9 released packages in total.

---

## 2. High-level architecture

The pipeline is seven stages. Stages are ordered by an irreversibility constraint: **anything
that can physically disturb the setup must happen before anything is fitted against the
setup**, because calibration is frozen into each recording at capture time.

```mermaid
flowchart TD
    S0["<b>Stage 0 — Setup &amp; aim</b><br/>glue object · fix fiducial board<br/>check_aim · place_object_preview<br/>stage0_rig_visibility"]
    S2a["<b>Stage 2a — Polycam scan</b><br/>object + board in one pass"]
    S1["<b>Stage 1 — Extrinsics</b><br/>wave the rig through the volume<br/>joint multi-tag PnP → pairwise fits<br/>→ pose-graph averaging"]
    S2["<b>Stage 2b–f — Registration</b><br/>static capture · orthophoto tag detect<br/>Umeyama similarity · flip check<br/>table plane · world scale k"]
    S3["<b>Stage 3 — Riser audit</b><br/>calipered block, vertical scale"]
    S4["<b>Stage 4 — Template</b><br/>segment · complete bottom<br/>anchor region · mesh-frame copy"]
    S5["<b>Stage 5 — Poke capture</b><br/>45–60 s force baseline + 5 pokes<br/>3 RGB-D streams + tactile, one manifest<br/>offline joint pose re-fusion"]
    S6["<b>Stage 6 — Tracking</b><br/>sample · project · CoTracker3<br/>triangulate · score · select 100"]
    S7["<b>Stage 7 — Package</b><br/>build · verify · <b>physical audit</b><br/>HTML visualisation"]

    S0 --> S2a --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S2 -. "shared by both takes" .-> S5
```

Three structural properties of the design are worth stating up front, because they are what
make the numbers trustworthy rather than merely self-consistent:

1. **One world frame, fixed by the fiducial board.** The world frame is camera
   `104122064031`'s optical frame. The board is bolted to the tabletop and never moves, for
   any object, across the entire programme. It is therefore the reference that answers "did a
   camera move?" — and the reason extrinsics can be reused across sessions weeks apart.
2. **The probe is the calibration target.** Camera-to-camera extrinsics are fitted from the
   same AprilTag rig that is later tracked. No separate checkerboard stereo rig, no separate
   calibration volume: the calibration samples come from exactly the working volume, viewpoints
   and tag sizes that the measurement will use.
3. **Everything is cross-checked against something it was not fitted to.** Three physical
   references enter the pipeline as *checks*, never as parameters: the calipered board pitch
   (84 / 124 mm), a calipered riser block, and an operator ruler against the object. A
   reprojection error computed through the model that generated the data proves nothing; that
   specific mistake cost three sessions before the rule was written down.

---

## 3. Hardware

### 3.1 Camera rig

Three **Intel RealSense D415** depth cameras on poles around a workbench, aimed at a point
between the fiducial board and the object so that both are in every frame.

| | |
|---|---|
| cameras | 3× D415, serials `104122064031` (world frame), `104122064169`, `145522066514` |
| streams | 640×480 RGB + aligned 16-bit depth, hardware-aligned per camera (`enable_sync`) |
| effective rate | ~9.3 fps, logged per frame (the capture loop is synchronous, not free-running) |
| host | Acer Predator Helios Neo 16, Ubuntu 20.04, ROS Noetic, Python 3.8 |
| depth role | **verification only** — depth never enters the tracking or template-fitting chain, which is what makes it a genuinely independent sensor for every gate that uses it |

The D415 is a rolling-shutter active-stereo camera with **no IMU**. USB bandwidth is the
binding constraint: three cameras at this resolution need to be spread across separate USB host
controllers or they drop frames. The workspace documents the laptop's actual PCI topology
(verified with `lsusb -t` + RealSense physical-port paths, correcting an earlier assumption
that the two Thunderbolt ports were independent controllers) and the known-good port split.

There is **no hardware inter-camera sync cable**. Temporal alignment comes from the capture
architecture instead (§9.1).

### 3.2 The fiducial board — the world anchor

A printed sheet of four `DICT_APRILTAG_36h11` tags, IDs **10–13**, 64.0 mm black-square edge,
on an 84 mm × 124 mm centre pitch (149.77 mm diagonals), lying flat on the tabletop and taped
down permanently.

It does four jobs:

- **Camera-motion detector.** `compare_aim.py` compares the board tags' pixel positions
  between two `check_aim.py` runs. Because the board cannot move, a pixel shift means a camera
  moved. Sub-pixel → reuse extrinsics; a few px → refit; tens → a pole was knocked. Measured
  0.00–0.28 px across a week and an intervening Polycam scan, which is what licensed reusing
  one extrinsics fit across three objects.
- **Scan-to-world registration target** (§6).
- **Table plane definition.** The board is paper lying flat on the desk, so its fitted plane
  *is* the tabletop — no separate plane fit, and no ambiguity about which surface is meant.
- **Absolute ruler.** Triangulating the tag centres through the rig-derived extrinsics and
  comparing against the calipered 84/124 mm pitch gives `k`, the world-scale factor (§6.4).

### 3.3 The instrumented poke rig

![The AprilTag poke rig: clear acrylic tube, 3-bladed tag mount at one end, tactile sensor cap at the other](../logs/Rig_view1.JPG)

A hand-held probe: a clear acrylic tube with a grey 3D-printed three-bladed mount
(`3Dprinting/april_tags_support.stl`) at one end carrying three 18.0 mm `tag36h11` markers
(IDs 0, 1, 2) arranged like a pinwheel — 120° apart in azimuth, each tilted 45° outward — and a
**XELA uSPa22** 4-taxel 3-axis force sensor in a printed cap (`3Dprinting/force_sensor_cap.stl`)
at the other end.

The pinwheel arrangement is not cosmetic. Three mutually tilted tags mean that any **two**
visible tags span a genuinely non-planar point set, which is what breaks the planar-PnP
two-fold ambiguity (§15.1). A flat 3-tag plate would not.

**Rig geometry — settled 2026-11-02, treated as frozen:**

| parameter | value | source |
|---|---|---|
| tag black-square edge | 18.0 mm | operator caliper, twice |
| tag-ring radius | 20.848 mm | derived, see below |
| tangential offset | 2.400 mm | derived, see below |
| tilt | 45.0° | CAD, confirmed by construction |
| azimuth order | 120°, 0→1→2 clockwise viewed down the tube from the tag end | empirically pinned; fixes a sign |
| lever arm `rig_center` → contact | **142.363 mm** | ring-gap measurement chain |

The radius is deliberately **not** the CAD pad centre (19.350 mm). The printed markers are
18 mm tags centred on 30 mm sheets glued to 25.2 mm pads by aligning **upper-left corners**,
not concentrically — so each marker centre sits 2.4 mm down-slope and 2.4 mm tangentially from
the pad centre. `scripts/rig_tracking/marker_placement.py` derives this with no free parameter.
Getting it wrong shrank the entire reconstructed world by 5–7 % (§15.3).

The rig frame's origin, `rig_center`, is a point on the tube axis at the tags' axial height;
`T_world_from_rig` tracks that point, and the shipped STL carries an 8.16 mm z-offset from its
own origin, documented in every package README.

### 3.4 Object preparation

Objects are **glued, taped or puttied to the tabletop before the scan**. This is a hard
requirement, not a convenience:

- `mark_anchor_region.py` ships the bottom vertices as "glued to the table — the Dirichlet
  boundary for a deformation solve". If nothing is glued, that boundary is fiction and the
  collaborator solves against it.
- An unsecured object slides and tips when poked, recording rigid-body motion as deformation.
- It must be secured *before* the scan, or the scan is stale by a few millimetres.

---

## 4. Stage 0 — scene setup and aim verification

**Goal:** make sure every camera can see what it needs to see, while fixing it is still free.

### 4.1 `check_aim.py` — graded aim stills

Captures one settled still per camera and grades it against an acceptance bar.

![Three-camera aim check: all four board tags decoded in every view, magenta object bbox, per-camera PASS/FAIL](../logs/20261109/cb_aim.png)

| what | target | typical measured |
|---|---|---|
| board tags decoded | 4/4 in all three cameras | 4/4/4 |
| tag edge | ≥ 25 px | 47–67 px |
| tag margin from frame edge | > 40 px | 42–166 px |
| object short side | ≥ 90 px | 89–148 px |

The two measurements are deliberately different in kind. Board tags use the **real
`cv2.aruco` detector** — so this is exactly what the registration will or will not see, not a
proxy. The object is an **HSV saturation blob**, which assumes a saturated object on a pale
table. That assumption is explicit, tunable (`--obj-min-saturation`) and known to fail on pale
objects: YellowToast read 42–49 px at the default and 89–98 px at `S>90`, where the overlay
confirmed the whole loaf. The standing rule is **always look at the overlay PNG before
believing either a FAIL or a PASS**.

One design detail that made the blob detector robust: **border-touching blobs are rejected.**
The object sits on a table and is never clipped by the frame edge, while every false positive
that kept winning — desk running out of frame, monitor bezel, cable shadow — always is.
Solidity was measured and deliberately *not* used, because the plush's own star shape
(0.39–0.51) overlaps the false blobs' (0.45–0.51) and separates nothing.

### 4.2 `stage0_rig_visibility.py` — the check `check_aim` cannot do

`check_aim` grades the board and the object. It cannot tell you whether the *rig's* tags are
still in frame when the tip is on the object — and they sit 142 mm above the contact point, so
a camera can pass every aim check and lose the rig on every poke.

The gate is measured, not modelled: the operator holds the tip in poke position,
`place_object_preview.py` saves a still per camera, and the gate counts decoded rig tags. The
acceptance is **≥ 2 tags in ≥ 2 cameras** (two tags to escape the planar flip, two cameras to
triangulate). Frame margin is read even on a pass — BrownSandwich's third camera decoded two
tags at a **3 px** margin, which works but has no tolerance for tube tilt, and that is recorded
in its caveats.

An analytic headroom model exists (`logs/20261109/aim_headroom.py`) and is explicitly labelled
a **screen, not a measurement**: it flagged YellowPuff at 116.8 mm and BrownSandwich at 96.8 mm
against a 142 mm lever arm, and both shipped fine, because a vertical world displacement does
not project at the in-plane board scale under a tilted view.

### 4.3 The standing rule: move the object, never the cameras

All three cameras share one frame, so re-aiming one invalidates the extrinsics and every
artifact fitted against them — a 15-minute rig wave plus a refit, minimum. Sliding the object
changes nothing that is calibrated. `place_object_preview.py` exists for exactly this: a live
window showing board tags *and* rig tags so the operator can slide the object with the rig held
in poke position until every camera reads OK.

### 4.4 Locating the object centre — resolve by projection

Stages 2 and 4 need the object's world centre. `locate_object_center.py` clusters points above
the table plane (DBSCAN, not a centroid — a centroid of "everything above the table" is a point
in empty space) and then resolves among candidates **by projection**: each candidate is
projected into all three cameras and compared against the object bbox `check_aim` already
found.

This matters more than it sounds. Clustering the registered *scan* can fail outright — on
CheeseBlock the scan was sparse enough around a 70 mm block that DBSCAN needed eps = 8 mm to
connect anything, which bridged the block into a 124 × 242 mm cluster, while eps ≤ 3 mm found
nothing. Clustering the **depth** cloud (≈5× denser, and takes no part in the board fit) works
— but even there the **largest cluster was the aluminium frame rails** (481 × 504 mm) with the
object 4th by point count. The projection test is decisive: the object scored **3/3 in-bbox and
every rival 0/3**.

---

## 5. Stage 1 — camera↔camera extrinsics from the probe itself

**Goal:** three camera poses in one world frame, metrically correct, with no separate
calibration apparatus.

### 5.1 Method

The operator waves the rig slowly through the whole working volume for ~4 minutes, keeping
≥ 2 of its 3 tags visible to each camera. `rig_fusion_live.py --record` stores **raw per-tag
corner detections**, not just solved poses — this is the single most valuable choice in the
stage, because it means extrinsics can be re-derived offline under any rig model or any
intrinsics without re-capturing (§15.2, §15.3 both depended on it).

Then, offline:

1. **`offline_extrinsic_samples.py`** — replays the recorded corners, solves each camera's
   `camera → rig_center` pose by **joint multi-tag PnP** (`multi_tag_pnp.py`), and emits one
   relative-pose sample per camera pair per frame. Only frames where a camera sees ≥ 2 tags
   contribute.
2. **`compute_extrinsics.py`** — robust (MAD-based) averaging per camera pair, with
   `--drop-ambiguous` and a reprojection-error cut.
3. **`pose_graph_extrinsics.py`** — makes the three independently-fitted pairwise poses
   mutually consistent by solving for one world pose per camera (reference pinned to identity)
   that best explains all pairwise measurements, then re-emitting the pairwise poses from
   those.

### 5.2 Why the pose-graph step exists

The three pairwise fits are independent and need not compose. Measured on the real rig:
going `031 → 169 → 6514` landed **13.6 mm / 2.08°** away from the directly-fitted
`031 → 6514`. That inconsistency is not cosmetic — the world-transform builder reaches each
camera along *one* path through the graph, so the loop error lands entirely on whichever camera
sits on the longer path, and every quantity that asks all three cameras to agree (the joint
board solve, triangulation, mesh registration) inherits it. On one session each camera fitted
the board to better than 1 px *individually* while the shared-pose joint solve sat at 5.6 px;
that gap was precisely this loop error.

The module's own docstring is careful about what it does and does not claim: it **redistributes
a measured inconsistency rather than hiding it**, and whether it actually helps has to be
checked against evidence the extrinsics were not fitted to.

### 5.3 Gate

**Loop closure before redistribution < ~6 mm.** c11 reference: **3.8 mm / 0.35°** from 2066
samples (740/727/599 per pair), 3–11 outliers rejected per pair. Loop closure is pure
self-consistency of three pairwise fits — no board, no object — which makes it the cleanest
early signal that the *rig model* is right.

---

## 6. Stage 2 — scan, world registration, table plane, absolute scale

**Goal:** put a photogrammetric scan of the scene into the camera world frame, metrically.

### 6.1 Polycam scan

The operator scans **the object and the whole marker board in one pass** with a phone. The
board is how the scan gets registered; a beautiful object scan with smeared tags is useless.

Technique dominates this stage, and the guide is specific about why:

- **Slow** (~2–3 s per step), **even distance** (pick a radius, hold it), **equal density in
  every direction** (a full circle, then a second at a different height), extra passes on
  undersides, **no hovering over the board** (hovering blurs the tags).
- A uniformly short scan is harmless — the registration is a **similarity** and absorbs one
  global scale exactly. **Unequal density between directions is what it cannot absorb**, and
  that is what uneven scanning causes.

Measured contrast between a good and a poor scan of the same object:

| | good (YellowToast `_02`) | poor (`_01`) |
|---|---|---|
| tag edge vs calipered 64.0 mm | 62.6–64.0 (~1 % short) | 60.3 (5.6 % short) |
| alignment scale `s` | 1.0089 | 1.0554 |
| template vs independent depth | **0.5 mm** | 4.5 mm |

There is a real tradeoff: the object-faithful re-scan smeared two board tags down to a 3-of-4
decode. **Three tags is geometrically safe**, so the object-faithful scan is preferred.

### 6.2 Board corners in the scan — detect, don't hand-pick

`detect_board_corners_3d.py` replaces hand-clicking corners in a 3D viewer.

![Raycast orthophoto of the scanned board with all four 36h11 tags decoded by cv2.aruco](../logs/20261109/cb_scan/orthophoto_board_detected.png)

How it works: cast a regular grid of parallel rays straight down the up-axis using
`o3d.t.geometry.RaycastingScene`, colour each hit by sampling the mesh texture at the
barycentrically-interpolated UV of the hit triangle — producing a true **orthophoto** of the
tabletop — then run the same `cv2.aruco` detector used everywhere else, and back-project the
subpixel-refined corners through the ray grid. No Open3D camera is involved, deliberately: the
pixel-to-world mapping is defined in the module and is therefore exactly invertible, with no
look-at/projection convention to get subtly wrong (a mirrored or transposed mapping is exactly
the class of bug this step must not have).

Two concrete gains over hand-picking:

1. **Tag identity comes from the decoded 36h11 payload, not from reading printed labels off a
   torn, warped Polycam texture.** A misread ID silently produces a *mirrored* registration
   that every metric reports as excellent (§15.4). A 36h11 code does not decode when mirrored,
   so a clean 4-of-4 decode is itself positive evidence the orthophoto is not reflected.
2. **Precision.** The picker snaps to the nearest mesh *vertex*, and the tabletop carries
   roughly one vertex per 5 mm; ArUco corners are subpixel-refined at ~0.1 mm per pixel.

This step also prints the board geometry **measured in the scan**, which is a free scale check
against the true 84 / 124 / 149.77 mm.

### 6.3 Registration and flip check

`mesh_align.py coarse` fits a **closed-form Umeyama similarity** (scale included) from the
board-corner correspondences, with `manual_tag_ids` taken from the picked-corners file to
bypass the mirror-ambiguous automatic search. The fine ICP stage is deliberately not run.

`check_registration_flip.py` is a separate acceptance check, because **nothing else in the
pipeline can catch a mirror flip**: the corner matcher uses pairwise centroid distances only,
and a rectangle's four labellings (identity, 180° in-plane, and the two reflections) preserve
every pairwise distance exactly. On 2026-08-25 the mirrored labelling scored *better* on
residuals and produced a scene reflected through the table plane that every registration metric
called excellent — they are structurally blind to it, because a reflection maps the board onto
itself.

The only signal that distinguishes them is an **off-plane landmark**: the cameras are above the
table, and a reflection puts them below it. Two checks run, weakest-sufficient first — signed
distance of tall structures from the table plane (C9: +0.33 m after the fix, −0.38 m before),
then landmark proximity to the real camera positions, which is strictly stronger because it also
catches a 180° in-plane rotation.

### 6.4 Table plane and world scale

The table plane is taken directly from the registered board pose (the board is paper lying
flat), written as `{point, normal, d}` with the convention stated in the file.

**`board_scale_check.py` computes `k`, the single most valuable number in the pipeline.** The
logic: the extrinsic baselines are derived from the **rig**, so their scale is set by the
assumed 18 mm rig tag; triangulating the **board** through those baselines therefore reports
the board's size in rig-derived units. If the board comes back short by a factor `k`, the whole
reconstructed world is scaled by `k`, and a lever arm applied in true millimetres misplaces the
tip by `L·(1−k)`.

It is the only check in the system that catches a uniformly mis-scaled world — every
self-consistent check passes one happily, and `mesh_align` fits a similarity, so the error gets
absorbed into `s` and every structural metric still passes. Design care: tag **centres** (mean
of four corners, far more robust and order-independent) triangulated over the long 84/124/150 mm
baselines, not the 64 mm tag edge, because small-target DLT triangulation is biased in this
setup.

Measured across the programme: **k = 1.0056** (c11), 1.0043 (YellowToast), 1.0015 (YellowPuff),
**1.0012** (BrownSandwich and CheeseBlock — the best figures the project has produced, implying
−0.2 mm of tip misplacement).

### 6.5 Gate — `stage2_registration_gate.py`

| check | threshold | representative |
|---|---|---|
| registered tabletop vs board plane | within ~1 mm | +0.06 mm (c11), +0.25 mm (BS), +0.20 mm (CB) |
| depth tabletop vs board plane | within ~3 mm | −1.6 to −2.0 mm |
| `det(R)` | exactly +1 | +1.000000000 |
| object: depth vs registered scan | < 40 mm | 14.6–16.2 mm |
| **world scale `k`** | within 2 % of 1.000 | 1.0012–1.0056 |

Two estimator lessons are baked into this gate (both cost a session, §15.9):

- **Measure the tabletop by its dominant flat mode, not by averaging a box.** Selecting
  "within 25 mm of the plane inside a 0.26 m box around the board" pulls in the aluminium frame
  rails: +1.87 mm with a 4.6–8.5 mm std, where the modal estimator read +0.10 mm. A large
  spread on what should be a flat surface is the tell that the *selection* is contaminated.
- **"Dominant mode" means the largest *flat* population, not the densest bin.** A Polycam
  artefact surface 16–22 mm below the real desk (26 % of the cloud; depth saw **0 of 579,188**
  points there) won the densest 0.5 mm histogram bin by **two counts** and put the tabletop at
  −16.6 mm at a 200 mm radius against +0.3 mm at 300 mm — nested selections of the same points,
  which cannot both be right. `modal_surface` now scores candidate peaks within 75 % of the
  densest by *concentration* and takes the most concentrated.

---

## 7. Stage 3 — independent vertical-scale audit

**Goal:** verify vertical scale without using the lever arm, the table plane or the
registration.

A difference of two recordings cancels all three, isolating vertical scale alone. Protocol: tip
on a marked X on the bare table (15 s hold) → slide a calipered block under → tip on the block,
same spot (15 s hold) → remove block → tip back on the X (15 s hold).

`riser_height_audit.py` compares the three settled holds along the unit table normal only — the
plane's location cancels. It is careful about what it establishes: a **local vertical
displacement scale**, conditional on equal contact geometry and orientation; unity does not
establish absolute height accuracy or settle the lever arm, and correlated video frames are not
treated as independent samples.

**Gate:** measured rise within ~2 mm of the block thickness. Reference: **34.605 mm against a
calipered 34.0 mm block**, with the two table holds agreeing to 0.49 mm. **If the rise is
~0.9×T, stop — there is a scale error in the rig-pose chain** (this is precisely the signature
§15.3 would have produced).

The protocol is the hard part: earlier attempts failed with 12° orientation mismatches and
86 mm of tip wander. The audit's hold-quality sub-gates (rotation spread ≤ 3°, between-hold
horizontal ≤ 5 mm) are hand-held limits and have never formally passed; the measurement is
accepted with that recorded.

---

## 8. Stage 4 — object template and boundary conditions

**Goal:** the object's rest geometry in world coordinates, closed at the bottom, with the glued
region marked.

### 8.1 `segment_plush.py` — crop

Crops a 3D ROI out of the registered world-frame scan: strictly above the table plane and
within a radius of the object centre, keeping the largest connected component. Returns a vertex
*mask* so triangles referencing dropped vertices go too.

**Choosing `--radius` is a sweep, not a guess.** The reported footprint diameter should
*plateau* at the object's own size; while it still tracks the radius you are cropping in
tabletop. BrownSandwich read 13.0 / 13.2 / 13.7 / 15.6 cm at radii 0.060 / 0.070 / 0.075 /
0.085, so 0.070 was right. Compare the plateau against the **diagonal** of the operator's
width × length, since the reported figure is a max extent.

A heavier alternative exists for objects the scan physically fuses to the table:
`sam2_multiview_segment.py` runs **SAM2** on each of the three calibrated views and lifts the
2D masks onto the mesh faces by ray-cast visibility, aggregating per-face confidence across
cameras; `fuse_segmentation.py` then fuses that with a texture-colour k-means mask (union over
the body for coverage, intersection near the table plane for a clean cut). This runs
split-process because SAM2 needs Python ≥ 3.10 while the ROS workspace is pinned to 3.8.

### 8.2 `complete_bottom.py` — close the mesh

The crop has no geometry below the table plane. This detects the open boundary loops, projects
each down onto the fitted table plane, triangulates a flat cap, and connects the cap back to the
observed rim with a deliberately plain triangulated skirt (the spec says *do not over-smooth the
observed surface*).

The implementation is more careful than a boundary walk, for a measured reason: a real scan's
open-boundary graph is not always a clean simple cycle. On the real mesh, 37 of ~98 boundary
components had vertices touching 4 or 6 boundary edges (branch points). Every vertex
nonetheless has *even* boundary-edge degree — a general topological fact for any triangle mesh,
not a property of this scan — so an **Eulerian circuit always exists** and decomposes exactly
into edge-disjoint simple cycles, each of which is then capped reliably.

Output: `plush_template_world.obj` (vertex-coloured) plus a sidecar `*_observed_surface.npy`
boolean mask (True = observed, False = synthesized), since OBJ has no per-vertex boolean slot.

### 8.3 `mark_anchor_region.py` — the Dirichlet boundary

Every synthesized cap vertex is by definition table-attached, dilated a few mesh-edge hops into
the observed rim (the ragged real boundary next to the cap is mechanically part of the glued
interface). Optional interactive addition exists but the default is fully non-interactive.
Output: `anchor_region.json` with `anchor_vertex_ids` plus provenance.

### 8.4 `export_mesh_frame_template.py` — the frame trap

`dataset_export.py --mesh` **re-applies** the alignment, so it must be handed the template in
*scan* coordinates; passing the world-frame template double-transforms it. This writes the
scan-frame copy by applying the inverted similarity to `v` lines, rotating `vn` without
translating or scaling it (direction vectors, not points — getting that wrong leaves shading
subtly inside-out), passing `f`/`vt`/materials through byte-identical, and printing a
round-trip residual (1e-6 mm is correct).

### 8.5 Gate — `stage4_template_gate.py`

This is the gate that caught an 11 mm scan error which had already shipped. The template's
height above the table must match **a ruler held against the real object** *and* **the depth
sensor**, which took no part in building the template.

| symptom | meaning |
|---|---|
| disagrees with the ruler **and** with depth | the scan is wrong — re-scan |
| agrees with depth, both differ from the ruler | suspect the ruler's definition |
| agrees with the ruler, depth is the outlier | suspect the comparison |
| large max-vs-modal spread | ragged top from a low-texture surface |

Two conventions are pinned rather than chosen:

- **Height is the raw `max`**, pinned by reproducing c11's published 99.5 mm. The candidate
  estimators (max / p99 / p95 / modal top) differ by 5.6 mm on a ragged mesh — enough to flip
  the verdict — so the convention must not be selected after seeing the answer. Reference
  ratios: c11 **1.005**; YellowToast `_01` **1.101 FAIL**, `_02` 1.051; YellowPuff 1.038;
  BrownSandwich 1.019; CheeseBlock 1.033.
- **Lateral extent is reported both ways**, principal-axis and rotation-invariant minimum-area
  rectangle, after the PCA version was found to over-read a square footprint by up to √2
  (§15.10).

Comparisons must apply the **same trim to both sides** — a 1 %-trimmed depth statistic against
an untrimmed template statistic overstated an error roughly threefold.

---

## 9. Stage 5 — synchronized poke capture

**Goal:** one recording in which, per frame, three calibrated views, the rig's 6-DOF pose and
the contact force are all available and mutually consistent.

### 9.1 Recording architecture

A ROS `ApproximateTimeSynchronizer` wrapper (`sync_core.py` / `sync_node.py`) exists and is
unit-tested with synthetic messages, including the headerless `xela_msgs/SensorData` case. But
**the production recorder is single-process**: `rig_fusion_live.py --record` owns the three
RealSense devices directly and calls `multimodal_recorder.py` per tick. The reasons are
concrete — a confirmed camera-ownership conflict with the ROS camera nodes, and the fact that
the loop already holds each camera's latest frame and computes the fused pose there.

What the recorder writes per tick, immediately (no buffering — sessions run long enough that
buffering every frame is not viable, and write failures should surface at once):

- `frames/<serial>/rgb_*.png` and lossless 16-bit `depth_*.png`
- a `manifest.jsonl` row: timestamps, per-camera **raw tag corner detections** (`corners`,
  `reproj_err_px`, per-camera rig pose, tag count), the fused `rig_pose`, `tactile_pose`, and
  the raw per-taxel forces
- `camera_meta.json`, written **once, eagerly, at construction**: per-serial intrinsics and
  depth scale, the full contents of the live `fitted_extrinsics.json`, tag size, rig geometry
  constants, and the git commit

That last file is the reproducibility mechanism and the origin of the pipeline's most important
ordering rule: **calibration freezes into every recording at capture time.** Re-fitting
extrinsics afterwards does nothing for an already-recorded session. Equally, a historical
session pins its own rig geometry, so later corrections to the defaults cannot silently change
an existing delivery.

A missing value is recorded as **null, never carried forward** — no pose this tick is visible
in the data rather than masked by a stale smoothed value. This "don't mask a gap" convention
runs through every downstream format.

### 9.2 The tactile chain

`xela_server` (vendor) → websocket → `xela_bridge_node.py` (native rospy bridge) →
`/tactile/sensor_data` (`xela_msgs/SensorData`) → recorder. `sensor_parser.py` is the single
place that knows the wire format: a flat 12-vector reshaped to (4 taxels × 3 axes), and — a
detail that matters for sync — the **sensor's own per-sample timestamp** is used, because the
outer `time`/`sendtime` fields rebroadcast the last cached sample at 70–100 Hz even between real
updates.

`run_tactile.sh --restart --label <OBJ>` is the standing launch command. Both flags are
defensive and both were added after a loss: `--restart` because `xela_server` has no websocket
retry and a stale one silently cost a session its tracking twice; `--label` because the server
prints ~10 lines a second and a wrapper left running from the previous object keeps appending to
*that* object's log during a new capture (§15.12).

### 9.3 Capture protocol

| phase | action |
|---|---|
| first 45–60 s | hold the rig **still, in frame, not touching the object, not resting on the table** — this is the force baseline the exporter needs |
| then | **5 pokes**: approach, press straight down, hold ~3 s, release, pause ~3 s |
| technique | keep the tube vertical, brace both elbows, vary where you poke (compliance contrast), never set the rig down on the table |

Pokes are delimited from the **force trace**, not from protocol timing, so long holds and long
pauses cost nothing — which is what lets a slow-recovering object be captured properly.

![Baseline-subtracted resultant force for one take: a 45 s baseline window, five clean poke holds, and the swept contact threshold](../logs/20261109/cb_force_trace_take2.png)

### 9.4 Mandatory offline joint pose re-fusion

The live recorder stores **single-tag** poses (lowest-reprojection-error tag, composed through
that tag), which is exactly the ~100 %-ambiguous planar case. `refuse_session_poses.py --write`
re-solves every timestamp jointly over **all** visible (camera, tag, corner) observations at
once and writes the result under a **new** field (`rig_pose_joint`), leaving the original pose
and all raw detections byte-identical and the re-solve re-runnable.

The solver (`joint_pose_fusion.py`) is a robust reprojection-error optimisation over a single
6-DOF pose: SE(3) parameterised by a left Lie-algebra perturbation, Cauchy loss via IRLS,
initialised from the previous timestamp or from the best per-camera tag-PnP estimate. It
explicitly supersedes an earlier approach of solving per-camera poses and averaging the SE(3)
matrices — averaging pose matrices throws away information a true joint solve keeps.

Measured effect on c11: rig-axis scatter p90 **58.9° → 5.97°**. Within poke holds, single-tag
poses scored 27.5–35.7° where joint poses scored 2.25–3.19°.

### 9.5 Gate — `stage5_capture_gate.py`

| check | threshold | representative |
|---|---|---|
| clean force runs | = operator's reported poke count | 5 (3 for YellowToast) |
| baseline before first contact | ≥ 45 s | 48–67 s |
| rig pose solved, **in-hold** | > 90 % | **100 %** on all nine shipped takes |
| (same, session-wide — not scored) | — | 78.6–97.5 % |
| **in-hold** axis scatter p90 | < ~8° | 2.25–5.97° |

The gate also **derives and prints the downstream parameters**: `--contact-threshold`,
`--contact-max-distance` and `--first-contact-s`. Deriving them here rather than letting each
step guess is what makes the later stages reproducible.

**Contact threshold is swept from the take's own force trace, never from k-sigma.** With
`baseline_std` ~0.002–0.005 N, 3σ sits inside the sensor's drift and would flag **52–71 %** of
all frames. The chooser takes the middle of the widest contiguous threshold band that yields the
**operator's reported poke count** — the operator count is load-bearing, because two cheaper
rules (modal run count, widest band) both pick the band where only the strongest poke survives,
since above every hold level the count collapses to 1 and stays there. c11: anything in
0.15–0.40 N gave the same five, so 0.3 N.

**Both the pose rate and the scatter are scored in-hold**, for the same reason: a session-wide
rate counts the 45–60 s baseline where the rig is parked off the object and whose frames are
trimmed before anything is tracked (§15.11).

---

## 10. Stage 6 — sparse multi-view surface tracking

**Goal:** 100 surface points, tied to the template, tracked in 3D through the deformation.

### 10.1 `sample_candidates.py` — 400 candidates on the template

Area-weighted random sampling on **eligible** faces (never a synthesized bottom-cap vertex, and
never a face that even *touches* one), oversampled, then greedy farthest-point sampling down to
400. FPS gives good coverage without the radius tuning true Poisson-disk sampling needs.

Each candidate is stored canonically as `point_id, face_id, barycentric[3], xyz_rest_world[3]`
— tied to the mesh surface, not to a raw XYZ. This is what makes the two takes of one object
comparable **point for point**: take 2 reuses take 1's `sample_points.h5` and only re-runs the
projection.

### 10.2 `project_candidates.py` — seeds with true visibility

Projects each candidate into each camera using the session's **frozen** `camera_meta.json`
poses and the `optimal_intrinsics` that match the *rectified* image (the frames on disk are
raw, so points must be projected with the K that matches `cv2.undistort`'s output, not the raw
K).

Visibility is **ray-cast against the template itself**, not merely in-frustum: a point is
visible only if a ray from the camera centre hits the mesh at approximately that point. This
also handles a residual "double-wall" mesh defect correctly with no special-casing — if a
candidate sits on an inner sheet with an outer sheet a few mm in front, the ray legitimately
hits the outer sheet and the point is correctly marked not visible.

### 10.3 `run_cotracker.py` — CoTracker3, per camera

One CoTracker3 pass per camera (the model tracks within a single video; it has no notion of
synchronized cameras), reusing the same global `point_id` across all three so the views can be
joined later. Only points visible in a given camera at rest are queried there; the rest stay
NaN rather than seeding a query at a meaningless pixel.

Three engineering decisions, each forced by a measured failure:

- **The streaming `CoTrackerOnlinePredictor`, not the offline model.** The offline predictor
  processes the whole video in one shot and CUDA-OOMs at ~9 GB on the 8 GB laptop GPU —
  confirmed independent of point count (the OOM is inside the per-frame CNN encoder, before
  query points are touched) and not fixable with autocast, since `InstanceNorm2d` stays fp32.
  The online model is a sliding-window recurrent tracker (`window_len=16`, `step=8`).
- **Tracking never starts at frame 0** (§15.5).
- **Only the active window is moved to the GPU.** An earlier version put the whole video
  tensor on the device, so any session over ~1200 frames OOMed before tracking a single frame.

`--trim-leading-still 3.0 --first-contact-s <S>` cuts the opening baseline hold — ~40 % of a
typical take, carrying no deformation — while keeping 3 s of lead-in so the approach stays
visible. **Frames between pokes are never trimmed.** `--first-contact-s` is mandatory in
practice (§15.6).

### 10.4 `triangulate_and_validate.py` — 3D with honest failure modes

For each `(point, frame)` visible in ≥ 2 cameras: a **Huber-weighted iteratively-reweighted
linear DLT** across whichever cameras are visible that frame, then each camera's own
reprojection error against the triangulated point.

`triangulation_valid` deliberately does **not** threshold on reprojection error at all — only on
camera count and the solved point landing in front of every camera used — so that "bad
triangulation" and "a known-worse camera reprojecting worse" stay distinguishable downstream
instead of being collapsed into one flag.

**Gate: < ~0.5 px per camera.** Measured 0.25–0.49 px across all nine shipped takes.

### 10.5 `score_motion.py` — motion, with a calibrated fallback

`motion_score[j] = max_t ||X_j^t − X_j^0||` over valid frames, where `X_j^0` comes from the
file's own `start_frame` attribute (never assumed to be 0).

For candidates that never achieve a 2-camera triangulation there is a **calibrated image-space
fallback**: pixel displacement converted to metres as `pixels · Z_rest / f` using that camera's
own intrinsics and the candidate's rest depth. The module is explicit that this is a **lower
bound** — it sees only motion perpendicular to the viewing ray and holds depth fixed — and every
point carries a `motion_score_source` label (`b'3d'` or `b'image'`) so the two measurements are
never silently mixed.

Also computed here: each candidate's **distance to the glued anchor footprint**, which on these
sessions is a stronger predictor of how much a point moves than distance-to-contact.

### 10.6 `select_final_points.py` — choosing the 100

`S_j = α·S_motion + β·S_track + γ·S_multiview + δ·S_coverage`, where the first three are static
per-point terms and coverage is evaluated greedily against what has already been chosen (it is
a property of the *set*). The spec's first instruction is "do not simply keep the 100
highest-motion points".

Three measured design decisions:

- **Every per-point term is ranked *within* `motion_score_source`, not globally.** The
  image-space fallback under-reports signal and noise by the same factor (0.57× and 0.50×
  measured), because both are the same projection being truncated — so an absolute millimetre
  threshold across both sources would cull single-camera points for being quiet when they are
  only being measured with a shorter ruler. Ranking within source removes the bias exactly, and
  the fallback's rank agreement with the 3D score is Spearman **+0.844**.
- **`n_valid_frames` is a gate, not a graded reward.** Measured, it correlates with
  `motion_score` at **−0.55** within 3D points: the points that lose frames are the ones near
  the poke, occluded by the rig coming in. Rewarding frame count would systematically deselect
  the deformation region the dataset exists to capture.
- **Reprojection error is deliberately not a selection term**, because a camera whose seeds
  were projected through its own wrong model reprojects beautifully (§15.2, §16).

Track reliability instead comes from **`pre_contact_motion`** — each point's measured
displacement before anything touched the object, i.e. a direct per-point noise floor, which is
near-independent of the motion score (Spearman −0.12) and therefore adds information.

### 10.7 `render_overlays.py` — QC a human can read

Per-camera overlay videos, a 3-up montage, a zoomed contact sheet and a quantitative QC figure.

![Six-panel contact sheet, each panel cropped to that camera's own tracked-point bounding box](../data/packages/CheeseBlock_poke_v1_take2/tracking/overlays/selected_100_contactsheet_zoom.png)

![Four-panel quantitative QC: visibility over time, pre-contact drift CDF, post-occlusion recovery, cross-view motion agreement](../data/packages/CheeseBlock_poke_v1_take2/tracking/overlays/selected_100_qc.png)

Every drawn artifact carries a defined meaning, and the choices are diagnostic:

| artifact | meaning |
|---|---|
| **colour** | keyed **only** by `point_id`, identical across camera panels — so cross-view disagreement is visible by eye |
| **filled disc / hollow ring** | CoTracker3 reports the point visible / tracked-but-occluded |
| **thin white outline** | that `(point, frame)` failed to triangulate — independent of visibility |
| **trail** | last 12 frames, **split at gaps rather than bridged** (a bridged gap draws a line the point never travelled — manufacturing exactly the artifact this pass exists to detect) |
| **white-haloed black cross** | the rig's contact point, from `contact_point_raw` |

The zoom crop is the point: the object covers less than a fifth of a 640×480 frame, so an
uncropped sheet cannot answer "is this point on the object".

The overlay step also computes a **calibration-independent HSV check** — tracked points should
sit on saturated object pixels, compared as a ratio against the table region within the same
frame.

---

## 11. Stage 7 — packaging, verification, physical audit

### 11.1 `build_package.py`

Assembles the package layout (§12) and generates a README that states every decision a consumer
would otherwise have to guess: which camera (if any) was excluded and why, that the videos ship
**rectified** to match the `uv` arrays, which force sign convention is shipped, which contact
point is shipped, and the exact composition needed to place the rig STL (units + 8.16 mm
offset).

### 11.2 `verify_package.py` — structural, reading **only** the package

Every check re-derives its expectation from the package's own files and never imports the
pipeline that produced them. The load-bearing check projects `xyz_triangulated` with
`T_world_from_cam` and `K_undistorted` from the package's own calibration and compares against
the packaged `uv` — one number that exercises the extrinsics, the intrinsics, the camera-axis
ordering and the world-frame claim at once.

It is explicitly **not** a check that the tracks are correct. 26 checks; 25/26 is the normal
result, because one saturation check divides by the frame-wide mean (which includes the object)
and fails on good data.

### 11.3 `stage7_audit.py` — the physical audit, and the actual acceptance

`verify_package` is structural: it checks the shipped files against each other. It cannot tell
whether the result is physically possible — and an earlier package passed it **26/26 while
being unusable**. The audit is the acceptance.

| check | threshold | c11 | YT v2 | BS 1/2 | CB 1/2 |
|---|---|---|---|---|---|
| contact points above the table | ≥ 99 % | 100 % | 100 % | 100 / 100 % | 100 / 100 % |
| contact points within 60 mm of template | ≥ 99 % | — | 100 % | 100 / 100 % | 100 / 100 % |
| **contact points inside the object envelope** | ≥ 95 % | 100 % | 100 % | 97.5 / 98.2 % | 99.6 / 99.8 % |
| tracked points inside object silhouette | ≥ 95 % | 98.8–100 % | 97.3–98.6 % | 100 % | 98.2–100 % |
| saturation vs the **table** | ≥ 1.3× | 1.39–1.70 | 1.75–2.62 | 3.79–7.00 | 3.45–5.62 |

Two of the arms are subtler than they look, and both are documented in the gate itself:

- **"Above the table" is weak alone** — a tip resting on the *tabletop* is also above the
  table, which is how a force-only contact flag once shipped a set-down event (§15.7).
- **The envelope check is the sign-free penetration measure**: the fraction of contact points
  inside the object's own height range **and** its p95 footprint radius. Neither quantity has an
  inside/outside blind spot, which is exactly what a signed distance against a non-watertight
  template does have (§15.8). It is also an independent catch for a tabletop set-down, since
  only the radius arm rejects one.

**Standing interpretation rule:** a contact point *below the template surface* is **expected,
not a defect** — the objects are deformable and the template is the static scan, so the
pressed-in surface is not represented in it. The acceptance criterion is that contact points
stay above the tabletop plane, plus the envelope check.

Indentation is reported per poke, inflation-corrected against depth at each poke spot, and is
expected to order by **compliance, not force** — more depth at less force means a softer region.

### 11.4 Interactive HTML visualisation

`make_export_session.py` + `scene_export_threejs.py` produce a single self-contained HTML file
with the textured Polycam scan, camera triads, the rig and sensor-cap CAD placed per frame, the
tactile point, force arrows and contact flag, with a scrub timeline and TrackballControls. It
exists because a fixed-angle render cannot answer "is the sensor cap actually touching the
object" — the top-down default foreshortens exactly the axis that would answer it.

`count_html_layers.py` verifies the layers are actually populated, because a specific silent
failure exists here: `tactile_pose` must be **deleted, never set to null**, since the playback
layer branches on key presence and a present-but-null key silently removes the tactile point,
the trail and the force arrows (§15.13).

---

## 12. The released data format

```text
<OBJ>_poke_v1_take<N>/
├── README.md                     conventions, per-field semantics, every known trap
├── CAVEATS.md                    measured gate numbers incl. arms that failed
├── calibration/
│   ├── cameras.json              T_world_from_cam, K_raw + distortion, K_undistorted
│   └── world_frame.json          what the world frame is; scan→world similarity
├── scene/
│   ├── plush_template_world.obj  completed template, world coords, per-vertex colour
│   ├── observed_surface_mask.npy bool — vertices actually seen by a camera
│   ├── anchor_region.json        vertices glued to the table (Dirichlet boundary)
│   └── table_plane.json          n·x + d = 0
├── rig/
│   ├── rig_mesh.stl              AprilTag mount as printed (mm; +8.16 mm z-offset)
│   ├── rig_pose.csv              frame, timestamp, tx..tz, qx..qw  (T_world_from_rig)
│   └── force.csv                 frame, timestamp, fx, fy, fz, contact_flag, cx, cy, cz
├── videos/
│   ├── <serial>.mp4              rectified colour, one per camera
│   └── timestamps.csv            frame, timestamp, t_relative
└── tracking/
    ├── sample_points.h5          the 400 candidates
    ├── tracks_all_candidates.h5  all 400, 3 cameras
    ├── tracks_selected_100.h5    ★ the deliverable
    ├── motion_scores.h5
    └── overlays/                 QC videos and figures
```

**Conventions** (stated in every README): metres, Newtons, seconds with absolute capture
timestamps preserved; `T_A_from_B` maps B → A; quaternions `[qx, qy, qz, qw]`; the world frame
is camera `104122064031`'s optical frame in OpenCV convention.

`tracks_selected_100.h5` arrays are `(P=100, T, C=3, …)`:

| dataset | shape | meaning |
|---|---|---|
| `uv` | (P,T,C,2) | pixel coords in the **rectified** image; NaN where untracked |
| `visibility`, `confidence` | (P,T,C) | CoTracker3's own outputs |
| `reprojection_error` | (P,T,C) | px against the triangulated point |
| `xyz_triangulated` | (P,T,3) | world-frame 3D track; NaN where < 2 usable views |
| `triangulation_valid` | (P,T) | whether that frame triangulated |
| `xyz_rest_world` | (P,3) | rest position on the template |
| `motion_score`, `motion_score_source` | (P,) | peak displacement + whether 3D or image-space |
| `anchor_distance`, `pre_contact_motion`, `n_valid_frames` | (P,) | per-point diagnostics |
| `score_*`, `selection_quality`, `selection_rank` | (P,) | every selection term, so the choice can be re-derived or re-weighted |

Design commitments visible in this format:

- **Never collapse two measurements that differ.** Raw and baseline-calibrated forces, sensor
  and world frames, sensor-reaction and force-on-object sign conventions, raw and snapped
  contact points — all exist in the source `dataset.json`; the package ships exactly one of each
  pair and names the other, so the two cannot be confused.
- **Gaps are explicit.** Untracked rows are NaN and blank, never dropped and never zero-filled;
  row N is always frame N.
- **Selection is auditable.** Every scoring term ships, so a consumer can re-weight rather than
  accept the 100 as given.

---

## 13. The five assets

Each object is glued to the table, scanned once, and (for the 2026-11-09 objects) captured as
**two independent takes with the scene untouched**, sharing one scan, one registration, one
table plane, one template, one anchor region and one calibration. The two takes track the
**identical 400 candidates**, so they are comparable point for point. They are *takes*, not
versions: neither supersedes the other.

| asset | object | takes | frames | pokes | contact frames | 3D pts /100 | reprojection (px) | world `k` |
|---|---|---|---|---|---|---|---|---|
| **c11** | gingerbread-octopus plush, saturated, well-textured — the easy reference case | 1 | 1149 (125 s) | 5 | 545 | **85** | 0.25 / 0.30 / 0.25 | 1.0056 |
| **YellowToast** | pale bread-loaf plush, small and low-contrast — the hard case | 1 (v2 re-scan) | 1486 (160 s) | 3 | 503 | 66 | 0.36 / 0.39 / 0.36 | 1.0043 |
| **YellowPuff** | melon-pan dome, ~113 × 108 mm, ~75 mm tall | 2 | 1604 / 1512 | 5 / 5 | 652 / 631 | 71 / 72 | 0.44–0.49 / 0.33–0.38 | 1.0015 |
| **BrownSandwich** | plush ice-cream sandwich, ~108 × 104 mm, 67.6 mm tall | 2 | 1427 / 1635 | 5 / 5 | 441 / 626 | 57 / 58 | 0.26–0.30 / 0.28–0.36 | **1.0012** |
| **CheeseBlock** | yellow foam cube, 70 × 70 × 70 mm | 2 | 1422 / 1465 | 5 / 5 | 469 / 590 | 62 / 60 | 0.25–0.34 / 0.32–0.37 | **1.0012** |

(Reprojection is the per-camera median, quoted as take 1 / take 2. Object dimensions for
YellowPuff / BrownSandwich are template-measured; CheeseBlock's are the operator's ruler.)

Other quality figures, all measured:

| asset | template vs ruler | template vs depth | tabletop vs board plane | pose in-hold | audit |
|---|---|---|---|---|---|
| c11 | 1.005 | — | +0.06 mm | 100 % | PASS |
| YellowToast v2 | 1.051 | **0.5 mm** | −0.25 mm | 100 % | PASS |
| YellowPuff | 1.038 | 2.0 mm | +0.36 mm | 100 % | PASS |
| BrownSandwich | 1.019 | 4.1 mm (gate arm defect, §15.10) | +0.25 mm | 100 % | PASS |
| CheeseBlock | 1.033 | 2.9 mm | +0.20 mm | 100 % | PASS |

**The object set is deliberately diverse in the dimensions that stress the pipeline**: a
saturated well-textured plush (easy), a pale low-contrast loaf (hard to segment and to seed), a
smooth dome (few features, good multi-view overlap), a layered sandwich, and a sharp-edged foam
cube (each camera sees a different pair of faces, so two-camera overlap is structurally poor —
which is why CheeseBlock ships ~60 3D points against c11's 85). The fraction of
single-camera points is a *property of object geometry*, reported rather than hidden.

Per-asset notes that the paper may want:

- **c11** is the reference delivery; most gate conventions were pinned by reproducing its
  published numbers.
- **YellowToast** exposed the largest class of defects: its first scan reconstructed the object
  ~8 % oversized (template/ruler 1.101, template-vs-depth 4.5 mm), and `v2` is the re-scan which
  agrees with depth to **0.5 mm**. Its v1 also carried a force-only contact event that was
  actually a **tabletop set-down** carrying the session's largest force (0.726 N) ~150 mm from
  the object — the discovery that added the proximity criterion to `contact_flag`.
- **BrownSandwich** has the best world scale (`k = 1.0012`) and best session-wide pose solve
  (96.6 / 96.9 %), and exposed two *gate* defects that both failed on good data (§15.9, §15.10).
- **CheeseBlock**'s square footprint exposed the degenerate-PCA extent bug, and its take 1
  exposed the session-wide-denominator bug.

---

## 14. Quality assurance: the gate system

Each stage ends in a script that prints PASS/FAIL with reference numbers and exits non-zero.

| script | stage | question it answers |
|---|---|---|
| `stage0_rig_visibility.py` | 0 | with the tip on the object, do ≥ 2 cameras still decode ≥ 2 rig tags? |
| `stage2_registration_gate.py` | 2 | is the scan in the right place, at the right size, not mirrored? |
| `stage4_template_gate.py` | 4 | does the template match the ruler and the depth sensor? |
| `stage5_capture_gate.py` | 5 | is this a usable take, and what contact threshold does it imply? |
| `stage7_audit.py` | 7 | **is the package physically possible?** — the acceptance |

Four design principles run through the gate system, and they are the transferable part:

1. **Run the gate rather than re-deriving the measurement.** Every gate encodes an estimator
   choice that was wrong at least once. The tabletop residual needs a dominant-mode estimator (a
   box selection reads +1.87 mm where the right one reads +0.10 mm); the template height needs
   the `max` convention; the contact threshold needs the operator's poke count.
2. **Pin an ambiguous convention by reproducing a known-passing run's published number**,
   before judging the new one. Choosing the estimator after seeing the answer is how a gate
   becomes decorative.
3. **Thresholds carry provenance.** `GATES.md` records, for every threshold, the measurement
   it came from and the run that pinned it — including which radius a published figure was read
   at, after a re-pin "failed" an estimator that was reproducing a run exactly.
4. **When a gate fails, investigate before accepting *or* dismissing it.** Two arms have been
   found mis-calibrated and failing good data; two separate defects have been found by believing
   a failing arm. Both errors are live, so neither reflex is safe.

**Testing.** The pipeline is developed TDD-first: 85 test files, 932 test functions across
211 modules. Pure numeric cores are separated from rendering/IO layers specifically so the
contracts that have bitten the project (pose-source semantics, the delete-don't-null rule, the
similarity round trip, the envelope estimator, the min-area extent) are unit-testable without
hardware or a session on disk. Estimator changes are **re-pinned against every shipped take**
before adoption — the two 2026-11-09 estimator fixes each ship with a re-pin script
(`bs_repin_modal_surface.py`, `cb_repin_pose_fraction.py`) demonstrating that **no previously
published verdict moved**.

---

## 15. Challenges encountered and how they were solved

This section is the core of the "robustness and accuracy" story. Each item is a defect that was
actually found in captured data, with the measurement that revealed it and the fix.

### 15.1 Planar-PnP two-fold ambiguity (the project's most expensive bug)

**Symptom.** A tube held near-vertical throughout a session reconstructed with its axis
wobbling to p90 ≈ 30° off vertical, and `rig_center` biased ~34 mm low.

**Cause.** A single AprilTag's four corners are **coplanar**, and `SOLVEPNP_IPPE_SQUARE`
returns two candidate poses. Measured over 3836 static-clip detections at ~0.5 m working
distance, the two candidates are tied to within **0.07–0.16 px** of reprojection error — two
orders of magnitude below normal corner-detection noise. No amount of averaging, better
lighting or temporal smoothing can disambiguate them; the solver effectively picks at random,
frame to frame.

**Fix, in three places.**
- **Rig design**: three tags at different azimuths *and* tilts, so any two together span a
  genuinely non-planar point set.
- **Solver**: `multi_tag_pnp.solve_joint_multi_tag_pnp` solves one PnP directly for
  `camera → rig_center` using all visible tags' corners at once, instead of solving per-tag and
  fusing afterwards.
- **Pipeline**: `refuse_session_poses.py --write` is **mandatory** after every capture, because
  the live recorder stores single-tag poses; and extrinsics only use frames with ≥ 2 tags.

**Measured effect.** Static rotation std 12.9° → 0.5°. Session axis scatter p90 58.9° → 5.97°.
In-hold, single-tag 27.5–35.7° vs joint 2.25–3.19°.

### 15.2 Intrinsics fitted to an already-rectified stream

**Symptom.** None visible — this is the point. Every structural check passed.

**Cause.** The stored per-camera intrinsics came from this repo's checkerboard pipeline and had
never been compared to anything outside the repo. The D415 delivers its colour stream
**already rectified** (the SDK reports `inverse_brown_conrady` with all-zero coefficients), yet
the stored files carried an 8-coefficient rational model fitted to that stream — coefficients
that are fitting noise (k1 = 27, k2 = 189, k3 = −840 on one unit) diverging to 119–347 px at the
frame edges. An over-parameterised distortion model trades directly against focal length, so
`fx` came out **1.8–4.1 % low**, and the three units scattered 2.09 % where the factory values
agree to 0.31 %.

**Why nothing caught it.** PnP range is proportional to assumed focal length, so every solved
point was biased 1.8–4.1 % toward its camera — ~11–20 mm at working distance — while a planar
target absorbs a focal error by moving in range: 0.84 vs 0.93 px reprojection under the two
models, while the solved range moves 11 mm.

**Fix.** `adopt_factory_intrinsics.py` replaces the stored intrinsics with the device's own
per-unit factory values. Because the recorder stores **raw corner detections**, every affected
session could be re-fitted offline (`offline_extrinsic_samples.py`) with no re-capture.

### 15.3 Marker geometry: the tags were glued corner-aligned, not centred

**Symptom.** The whole reconstructed world came out **5–7 % short**, and — because `mesh_align`
fits a similarity — that scale was absorbed into `s` and *every structural check still passed*.
The only quantity entering in true millimetres was the lever arm, so it alone failed to shrink,
dropping the tactile tip ~10 mm.

**Cause.** The rig model used the CAD **pad** centre (19.350 mm radius). The printed markers are
18 mm tags on 30 mm sheets glued to 25.2 mm pads by aligning **upper-left corners**. That puts
each marker centre 2.4 mm down-slope and 2.4 mm tangentially from the pad centre, making the
real ring ~9 % larger than modelled — so PnP solved the rig too close to every camera.

**The subtler half:** the tangential component **cannot be expressed as a radius**. Translating
a marker inside its own plane moves its centre without rotating its normal, so the position
azimuth shifts 6.5° while the normal's does not. A radius-only model gets the distance right and
the azimuth wrong. The geometry is now derived with no free parameter in `marker_placement.py`
and the tangential offset is a first-class constant.

**Verification against four references fitted to nothing:** a calipered 34 mm riser block
(measured 34.605 mm), the object height by ruler (99.5 vs ~99 mm), the calipered board pitch
(k = 1.0056), and the registered tabletop landing +0.06 mm from the board plane.

**Process fix:** geometry profiles (`--geometry-config`) are **copied into each session/package**
so a later measurement cannot silently change an existing delivery, and historical sessions pin
their own geometry in `camera_meta.json`.

### 15.4 The mirrored registration that scored *better*

**Symptom.** A registration that every Step-6 metric reported as excellent, with the scene
reflected through the table plane.

**Cause.** Corner-group matching used pairwise centroid distances only, and a rectangle's four
labellings — identity, 180° in-plane, and the two reflections — preserve every pairwise distance
exactly. The mirrored labelling scored slightly *better* on residuals. Board-corner alignment
and board reprojection are structurally blind to it, since a reflection maps the board onto
itself. The proximate trigger was reading tag IDs off a torn, warped scan texture.

**Fix, three layers.** (a) Tag IDs come from the **decoded 36h11 payload**, and a 36h11 code
does not decode mirrored, so a clean decode is positive evidence; (b) `manual_tag_ids` bypasses
the ambiguous auto-search entirely; (c) `check_registration_flip.py` adds an **off-plane
landmark** test — the cameras are above the table, a reflection puts them below — with a
landmark-proximity arm that also catches a 180° in-plane rotation the sign test cannot.

### 15.5 Black frames and drifting white balance at session start

**Symptom.** On provably static footage, every tracked point wandered off the object from the
first frame — median 71 px displacement-from-seed by frame 70.

**Cause.** The RealSense colour streams start before auto-exposure settles. The first 4–6
frames of each camera are **pure black** (mean grayscale exactly 0.0), followed by a ~5-frame
brightness ramp (68 → 80 → 92 → 106 → 121 → settled ~125). Seeding CoTracker3's queries there
gave every point an appearance template built from a black image.

**Second limb, found later:** the **white balance** drifts too, and for much longer. On one
object's region, R−B reads **+41 at frame 20, +18 by frame 300, −6 at frame 620**, while the
frame-wide saturation mean barely moves. Consequences: absolute HSV values are **not comparable
across a session** (compare ratios within one frame), and seeding on a *settled* frame is
strictly better than seeding at frame 20, because the appearance templates then match the white
balance of the frames being tracked.

**Fix.** `first_exposed_frame()` / `common_start_frame()` detect the settled frame generically
(brightness floor + brightness-derivative test relative to the session median, plus a margin),
and a multi-camera step shares one start frame (the latest) to keep arrays aligned.

**Generalised standing rule:** *any hardcoded reference frame index is a latent bug.* An overlay
QC check defaulted to frame 20 and silently stopped working once trimming could push the start
frame to 541 — frame 20 held no tracked points and the HSV readout printed int64-min garbage
from an all-NaN median.

### 15.6 The trimming heuristic that would have discarded three pokes

**Symptom.** On YellowPuff, the automatic "cut the opening hold-still window" logic selected
poke 3 as the hold, which would have trimmed away pokes 1–3 — violating the rule that frames
between pokes are never trimmed.

**Cause.** The heuristic assumes the opening hold is the steadiest part of the take. That is
**false whenever the operator holds the rig in the air**: unsupported, it never settles within
the 5 mm tolerance, while every poke hold has the tip *braced* against the object and is rock
steady. The only still runs in the entire 51 s-baseline session were the five poke holds. Taking
the *first* run instead of the longest does not help (it is poke 1), and no tolerance makes a
hand-held baseline steadier than a braced press.

**Fix.** `--first-contact-s` (printed by the Stage 5 gate) bounds the stillness search to end at
or before first contact and supplies the cut point directly when no baseline hold is
detectable; the run hard-errors if the computed start lands at or after first contact. **Both
branches are normal and both occur in shipped data** — BrownSandwich take 1 had no detectable
hold and cut from the measured contact frame; take 2, minutes later by the same operator, did.

### 15.7 "Contact" that was the tabletop

**Symptom.** On YellowToast v1, a 6-frame event carrying the session's **largest** force
(0.726 N) with the tip ~150 mm from the object.

**Cause.** `contact_flag` was force-only. Setting the rig down on the table registers as
contact, and no force threshold can remove it — the event is above every poke. Worse, the
"contact points above the table" audit **passes it happily**, because a tabletop is above the
table.

**Fix.** `--contact-max-distance 0.04` additionally requires the tip to be near the template.
Genuine pokes scored 13–27 mm from the template; the set-down 129–131 mm; anything in 30–60 mm
behaves identically. The flag is off by default so older exports keep their semantics. A second,
independent catch was added later in the envelope check (§15.8), where only the *radius* arm
rejects a set-down.

### 15.8 A signed distance with no defined sign

**Symptom.** The audit reported the tactile tip ~25–33 mm **outside** the object on every poke,
triggering a full investigation — when the tip was in fact 7.7 mm from the dome's axis at 37 mm
height, well inside a dome spanning 0–77.8 mm.

**Cause.** `compute_signed_distance` is only defined on a **watertight** mesh.
`is_watertight()` is False for `plush_template_world.obj` in *every package the project has
shipped* — these are reconstructions with a synthesized cap, not closed solids. On an open mesh
the sign is arbitrary.

**The compounding error:** a KD-tree nearest-neighbour check against a depth *surface* cloud was
used to "confirm" the finding, and agreed — because it has the **identical blind spot**: the
same distance inside or outside. **Two measures agreeing is not evidence when they share a
failure mode.**

**Fix.** `_common.envelope_containment()` is a sign-free measure — the fraction of contact
points inside the object's own height range **and** its p95 footprint radius — scored as a gate
at ≥ 95 %. `mesh_is_watertight()` is called on **every** run so the indentation line *prints its
own precondition* instead of relying on the reader knowing the issue, and the block is tagged
`SIGN UNRELIABLE` when the template is open. Re-scored retrospectively: c11, YellowToast v2 and
both YellowPuff takes are **100 % inside the envelope**, directly contradicting the signed
distance that started the investigation.

### 15.9 A scan surface that does not exist, and the estimator it fooled

**Symptom.** The Stage 2 gate reported the registered tabletop **−16.6 mm** from the board plane
at a 200 mm radius while reading **+0.3 mm** at 300 mm — on *nested* selections of the same
points.

**Cause.** The BrownSandwich Polycam scan contained reconstructed geometry 16–22 mm *below* the
real desk: 5073 vertices, 26 % of the cloud within 200 mm of the board, spread over 8 mm. Depth
saw **0 of 579,188** points there. Because `modal_surface` took the single densest 0.5 mm bin,
this thick-but-numerous slab beat the true tabletop by **two counts**.

**Fix.** `modal_surface` now picks, among peaks within 75 % of the densest, the most
*concentrated* (fraction of the ±3 mm core within ±0.75 mm) — which is what its docstring always
claimed ("the single largest **flat** population"). Re-pinned against three prior objects with
no verdict moved.

**Two transferable rules.** *When a radius-nested pair of measurements disagree, the estimator
is the suspect* — the data cannot be two things at once. And *a scan can contain a surface that
does not exist; depth is the cheap way to ask whether it does*, being an independent sensor
looking at the same place.

### 15.10 Three gate arms that failed on good data

A distinct failure family: the measurement is right and the *gate* is wrong. All three were
caught by predicting what a correct object should score.

**(a) Comparing `max` to `max` across 600× different sample counts.** The Stage 4 depth arm
reported template max 67.6 mm vs depth max 71.7 mm — a 4.1 mm gap against a 3 mm limit —
comparing **386 template vertices against 234,328 depth points**. The far tail of a 234k-point
stereo cloud is not the same statistic as the max of a 386-vertex mesh, however both are spelled
"max". Every matched statistic passed: pointwise median over the top face **+1.48 mm**, modal
top 2.2 mm, p99 2.5 mm. The diagnostics that ruled out benign explanations are the useful part:
**38 %** of the object's depth cloud sat above the template max (too much for a sampling tail),
depth read the *table* at −0.97 mm in the same session (so no global bias), and the gap was
**uniform across the face** (+2.03 → +1.21 mm outward) rather than rim-concentrated (so not the
known stereo edge over-read). Still open — fixing it requires re-pinning two published numbers.

**(b) Principal axes on a square footprint.** `trimmed_extent` projects onto PCA axes
specifically so a diagonally-placed object is not reported as a square — but when the two
principal variances are equal, the SVD axes are **arbitrary** and the extent reads up to √2 too
large. CheeseBlock's 70 mm cube reported **87.2 × 81.3 mm against a 70 mm ruler**, and the
printed hint sent the reader after the *ruler's* definition. The rotation-invariant minimum-area
rectangle reads **69.4 × 64.6 mm** on the same vertices. The clincher: the axis-aligned extent
predicted for a 70 mm square at the measured −73.8° is **86.7 mm** against the 87.2 mm reported
— the arm was measuring the block's *rotation*, not its size. Fixed by adding
`min_area_extent()` and reporting both.

**(c) A rate whose denominator included frames the deliverable never uses.** CheeseBlock take 1
FAILED "rig pose solved on > 90 % of frames" at **78.6 %** while solving **465/465** poke-hold
frames — every frame of all five pokes. All 305 missing poses were in the 61.6 s pre-contact
baseline, where the rig is parked off the object and whose frames are trimmed before anything is
tracked. Take 2, recorded minutes later by the same operator, read 98.4 % over its baseline and
passed on *the same quality of poke data*. The gate already drew exactly this distinction one
line below for axis scatter. Fixed by scoring `pose_fraction_in_hold()` and printing both;
re-pinned against all six takes then shipped, **every one 100 % in-hold**, no verdict moved —
and one take had been sitting 0.1 % from failing the old gate on perfect data.

**Generalised:** *before believing a rate, check that the denominator is frames the deliverable
actually uses*; and *two quantities spelled alike are not necessarily the same measurement*.

### 15.11 Clustering that found the frame rails

**Symptom.** Automatic object location returned a 481 × 504 mm "object".

**Cause.** The largest cluster above the table plane is the aluminium frame rails; the object
was **4th by point count**. On the scan, DBSCAN additionally needed eps = 8 mm to connect
anything around a 70 mm block, which bridged it into a 124 × 242 mm blob, while eps ≤ 3 mm found
nothing at all.

**Fix.** Cluster the **depth** cloud (≈5× denser, and independent of the board fit) and resolve
candidates **by projection** into all three cameras against the bbox `check_aim` already found:
3/3 in-bbox for the object, 0/3 for every rival. *Never take the largest cluster on faith.*

### 15.12 Operational failures that cost sessions

Not algorithmic, but they cost as much time as the algorithmic ones, and the fixes are part of
the pipeline's robustness.

- **Stale tactile server.** `xela_server` has no websocket retry, and the launch wrapper reused
  an already-listening instance by default, so unplugging/replugging the sensor did **not** pick
  up the new connection. One session lost live tracking to this twice. Fix: `--restart` always,
  which restarts the server first and the bridge after (restarting the server drops the bridge's
  connection too).
- **Log collisions between objects.** The server prints ~10 lines a second, so a wrapper left
  running from the previous object kept appending to *that* object's log throughout a new
  capture. Fix: the wrapper owns its log path via a mandatory `--label`.
- **Session blending.** Recorders **append, they never replace**, and two objects can share a
  date tag. A second `static_registration_<DATE>` was silently blended into the previous
  object's session. This has corrupted data twice. Fix: a standing rule that *every* artifact
  carries a per-object prefix — session names, gate JSONs, table plane, alignment, picked
  corners — and `ls` for collisions *before* the first recording.
- **Host-RAM OOM that looks exactly like a hang.** The tracker peaks ~5.6 GB of host anon-rss on
  a ~1500-frame session and the overlay renderer is comparably hungry; running both at once on a
  15 GB laptop got the tracker **OOM-killed by the kernel with no traceback and no output** —
  the log ended after the model-load line. Confirmed via `dmesg`. Fix: documented as a hard
  "do not run these concurrently", plus the GPU-side fix of transferring only the active
  16-frame window.

### 15.13 A null that silently deleted three visualisation layers

`playback_session.tactile_pose_for_row` branches on `field in row`, so a key present with a
**null** value returns `None` rather than deriving the pose — silently removing the tactile
point, the tactile trail *and* the force arrows. The fix is a contract (`tactile_pose` must be
**deleted, never nulled**) enforced by `make_export_session.py`, which refuses to write a null
and asserts the key is absent afterwards, with a pure unit-testable core and a layer-count
verifier as the backstop.

---

## 16. Cross-cutting methodology lessons

These are the generalisations the project extracted, and they are arguably the most transferable
contribution:

1. **Self-consistency is not evidence.** A reprojection error computed through the model that
   generated the data proves nothing. A camera whose seed pixels were projected through its own
   *wrong* model reprojects at 0.53 px while its tracks sit on the table beside the object; its
   pre-contact drift (0.46 px) looks fine too, because a track parked on a static surface is
   perfectly self-consistent. What detected it was **colour saturation** — an independent
   property.
2. **Two measures agreeing is not evidence when they share a failure mode.** The signed-distance
   and nearest-neighbour-to-depth checks agreed precisely because both are blind to inside
   versus outside.
3. **Keep at least one measurement that is fitted to nothing.** The three physical rulers — the
   calipered board pitch, a calipered riser block, an operator ruler on the object — are the only
   checks that can catch a uniformly mis-scaled world, and `k` is the only one of them that runs
   every session.
4. **Cross-check with a sensor that took no part in the fit.** Depth never enters the template
   or the tracking chain, which is exactly what makes it a valid check on both — and what proved
   that a 26 %-of-cloud scan surface did not physically exist.
5. **Store raw observations, not just derived quantities.** Because the recorder stores raw tag
   corners, two separate calibration errors (intrinsics, rig geometry) were corrected offline on
   already-captured data with no re-capture. This single decision saved more time than any other.
6. **Freeze calibration into the recording, and pin conventions per artifact.** A session carries
   its own intrinsics, extrinsics, rig geometry and git commit; a package carries its own
   geometry profile. A later correction cannot silently change an old delivery.
7. **A passing check count is not acceptance.** One package passed 26/26 structural checks and
   was physically unusable. The physical audit is the acceptance.
8. **When a gate fails, check the instrument before the data — and check the data before
   dismissing the gate.** Both reflexes have been wrong here; both errors are live.
9. **When nested selections disagree, suspect the estimator.** The data cannot be two things at
   once.
10. **Check what the denominator contains and whether two same-named statistics are comparable.**
    A session-wide rate and a sample-size-dependent `max` both failed good data.
11. **Measure the flagged set before theorising about mechanisms.** Several investigations
    chased novel mechanisms when a sibling pipeline step had already documented the real cause.
12. **Do the simple measurement first.** Run the operator's proposed procedure verbatim and show
    output a human can judge, before building estimator machinery.

---

## 17. Known limitations and open issues

Stated plainly, because the packages state them too:

- **`sensor_to_rig_rotation` is an inherited identity and remains independently unverified**, in
  every delivery. Force *direction* therefore carries an unquantified rotational uncertainty;
  force *magnitude* does not.
- **The Stage 4 depth-height arm is known mis-calibrated** (sample-size-dependent `max`
  comparison, §15.10a). Open — fixing it requires re-pinning two published numbers.
- **A 0.73 mm unexplained discrepancy in the lever arm**: the ring-gap chain gives 142.363 mm
  while a caliper route from the marker sheet's top edge gives 143.09 mm.
- **The riser vertical-scale audit (Stage 3) was not run for the 2026-11-09 sessions** by
  operator instruction. What transfers from the earlier measurement does so only insofar as the
  rig model and camera poses are unchanged — which `compare_aim`'s 0.00 px median board shift
  supports, but which is an inference, not a measurement for those sessions.
- **The audit's hold-quality sub-gates have never formally passed.** They are hand-held limits;
  measurements are accepted with that recorded.
- **40 % of points are single-camera on box-like objects**, with image-space-fallback motion
  scores that are lower bounds. Reported per package, never hidden; consumers are told to filter
  on `motion_score_source`.
- **Indentation magnitudes are informative; the indentation *sign* is void** on a non-watertight
  template.
- **Templates are not watertight**, which is a limitation for any consumer wanting a closed
  volume.
- **The "within 60 mm of the template" audit arm is tautological** whenever
  `--contact-max-distance 0.04` was used; it is meaningful only against a force-only flag.
- **No hardware inter-camera sync.** Temporal alignment is per-frame-manifest, at ~9.3 fps; the
  capture is quasi-static by protocol (3 s holds), so this is adequate for the target use but
  would not be for dynamic impacts.
- **`verify_package` 25/26 is the normal result** for a non-saturated object, due to a
  frame-wide-mean saturation check; the honest version is in the audit.

---

## 18. Appendix A — script index

### `scripts/rig_tracking/` — probe tracking, extrinsics, aim
| script | role |
|---|---|
| `rig_geometry.py` | the frozen rig model (radius, tilt, tangential offset, lever arm, tag→rig transforms) |
| `marker_placement.py` | derives marker centres from measured sheet/pad dimensions, no free parameter |
| `single_tag_pose.py` / `multi_tag_pnp.py` | planar single-tag PnP (ambiguous) / joint multi-tag PnP (the fix) |
| `joint_pose_fusion.py` | robust SE(3) IRLS solve over all (camera, tag, corner) observations |
| `rig_fusion_live.py` | live 3-camera fused viewer **and the production recorder** |
| `offline_extrinsic_samples.py` → `compute_extrinsics.py` → `pose_graph_extrinsics.py` | the extrinsics chain |
| `refuse_session_poses.py` / `offline_refusion.py` | mandatory offline joint pose re-solve |
| `check_aim.py` / `compare_aim.py` / `place_object_preview.py` / `multi_cam_preview.py` | aim and placement |
| `board_scale_check.py` | **world scale `k`** against the calipered board |
| `riser_height_audit.py` | vertical-scale audit against a calipered block |
| `extrinsics_consistency_probe.py`, `rig_center_spread.py`, `tag_ambiguity_diagnostic.py` | diagnostics |
| `rig_kalman.py`, `se3_kalman.py`, `savgol_slerp.py`, `smooth_session.py` | pose smoothing (offline, optional) |

### `scripts/scene_mesh/` — scan registration and template
| script | role |
|---|---|
| `detect_board_corners_3d.py` | orthophoto raycast + ArUco decode → board corners in mesh coords |
| `mesh_align.py` | Umeyama similarity scan→world (+ optional fine ICP, not used) |
| `check_registration_flip.py` | the mirror/rotation acceptance check |
| `locate_object_center.py` | DBSCAN on depth + resolve by projection into check-aim bboxes |
| `segment_plush.py` / `sam2_multiview_segment.py` / `fuse_segmentation.py` | object segmentation (geometric / SAM2 multi-view / fused) |
| `complete_bottom.py` | Eulerian boundary decomposition, cap + skirt |
| `mark_anchor_region.py` | the Dirichlet boundary vertex set |
| `export_mesh_frame_template.py` | scan-frame copy for the exporter |
| `grid_pose.py`, `board_pose.py` | joint board-grid pose solve |

### `scripts/tactile_sensor/`
`sensor_parser.py` (wire format), `xela_bridge_node.py` (websocket → ROS), `run_tactile.sh`
(`--restart --label`), `tactile_recorder.py` / `record_tactile.py` (standalone recording),
`baseline_stats.py` / `log_baseline.py` (at-rest baseline and drift), `watch_peak.py` (live).

### `scripts/multimodal_sync/`
`multimodal_recorder.py` (per-tick writer + `camera_meta.json`), `sync_core.py` / `sync_node.py`
(ROS approximate-time join), `dataset_export.py` (the documented `dataset.json` contract:
forces, contact derivation, poses, mesh registration), `make_export_session.py`,
`scene_export_threejs.py` / `scene_visualizer_*.py` (visualisation), `playback_session.py`,
`count_html_layers.py`.

### `scripts/sparse_tracking/`
`sample_candidates.py` → `project_candidates.py` → `run_cotracker.py` →
`triangulate_and_validate.py` → `score_motion.py` → `select_final_points.py` →
`render_overlays.py` → `build_package.py` → `verify_package.py`; plus
`retriangulate_tracks.py` (rebuild 3D from stored 2D under a new camera model, including the
`remap_uv_to_raw_pixels` step that must not be skipped) and `validate_tracks.py`.

### `scripts/capture_gates/`
`_common.py` (shared loaders + the `modal_surface`, `trimmed_extent`, `min_area_extent`,
`envelope_containment`, `mesh_is_watertight` estimators), `stage0_rig_visibility.py`,
`stage2_registration_gate.py`, `stage4_template_gate.py`, `stage5_capture_gate.py`,
`stage7_audit.py`.

### `scripts/camera_calibration/`
`intrinsic_calibration.py`, `stereo_calibration.py`, `adopt_factory_intrinsics.py`,
`utils/calib_io.py`, per-serial `calib_param_<serial>.json`.

---

## 19. Appendix B — reference numbers

What a healthy run looks like, by stage (c11 = the reference delivery, 2026-11-02;
YellowToast v2 = the hard case, same day):

| stage | metric | c11 | YellowToast v2 | gate |
|---|---|---|---|---|
| 0 | board tags decoded | 4/4/4 | 4/4/4 | 4/4 all cameras |
| 0 | tag edge / margin | 47–67 px / 42–166 px | same | ≥25 px / >40 px |
| 1 | `compare_aim` median shift | 0.00–0.28 px | reused | sub-px to reuse |
| 1 | extrinsics loop closure | **3.8 mm / 0.35°** | reused | < ~6 mm |
| 2 | world scale `k` | 1.0056 | 1.0043 | within 2 % |
| 2 | tabletop vs board plane | **+0.06 mm** | −0.25 mm | ~1 mm |
| 2 | board joint-grid reprojection | 3.32 px | 3.31 px | — |
| 2 | alignment `s` | — | 1.0089 | — |
| 3 | riser rise vs calipered 34.0 mm | **34.605 mm** | not run | ±2 mm |
| 4 | template height vs ruler (max) | 99.5 vs ~99 → 1.005 | 84.3 vs 80.2 → 1.051 | 0.92–1.08 |
| 4 | template vs independent depth | — | **0.5 mm** | ≤3 mm |
| 5 | pokes / baseline | 5 / ≥45 s | 3 / 67.1 s | = operator count / ≥45 s |
| 5 | rig pose solved (in-hold) | 100 % | 100 % | >90 % |
| 5 | axis scatter p90 (in-hold) | 5.97° | 2.25–3.19° | < ~8° |
| 5 | contact threshold | 0.3 N (band 0.15–0.40) | 0.11 N (band 0.07–0.14) | swept, not k-sigma |
| 6 | triangulation reprojection | 0.25 / 0.30 / 0.25 px | 0.36 / 0.39 / 0.36 px | < ~0.5 px |
| 6 | at-rest tracks vs template | 2.33 mm (nearest vertex) | 0.23 mm (nearest surface) | ~3 mm |
| 6 | 3D-tracked points shipped | 85/100 | 66/100 | reported, not gated |
| 7 | contact points above table | 100.0 % | 100.0 % | ≥99 % |
| 7 | contact points inside envelope | 100 % | 100 % | ≥95 % |
| 7 | `verify_package` | 25/26 (known check defect) | 25/26 | — |

Caveat on the **at-rest** metric, recorded because it is easy to over-read: it is largely
**self-referential** (candidates are seeded *from* the template, so at rest they return to their
own seeds nearly by construction — 74 % inside, 26 % outside, symmetric scatter). It measures
tracking drift, not template correctness. Only the ruler and depth say anything independent
about the template.
