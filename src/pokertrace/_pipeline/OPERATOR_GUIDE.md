# OPERATOR_GUIDE.md — what the human does, and what to watch

The at-the-laptop runbook for one capture session. `PIPELINE.md` has the commands; this has
the **physical craft and the decision points** — the things that are not in any script and
that have cost this project whole sessions when done wrong.

Read the four rules below once. Everything after them is the session itself.

---

## Seven rules

1. **Calibration freezes at capture time.** `rig_fusion_live.py --record` copies the current
   intrinsics, extrinsics and rig geometry into the session. Re-fitting afterwards does
   nothing for an already-recorded session. **Extrinsics must be final before you record.**

2. **Anything that disturbs the setup happens before anything is fitted.** Scanning means
   walking around with a phone near the camera poles. Order: aim → scan → *then* calibrate,
   register and capture.

3. **Recorders append, they never replace.** Always a fresh `--output` name. Blending two
   sessions has silently corrupted this project's data twice.

4. **A passing check count is not acceptance.** `c10_poke_v1` passed 26/26 structural checks
   and was physically unusable. The physical audit in Step 9 is the acceptance.

5. **The marker board is fixed to the table and stays there, for every object.** It is the
   reference that answers "did a camera move?" — `compare_aim.py` compares the board tags'
   pixel positions between two `check_aim.py` runs, and the board being bolted down is what
   makes a shift in those pixels mean *the camera* moved. Sub-pixel means nothing moved and the
   extrinsics can be reused; a few pixels means re-fit; tens means a pole was knocked.
   **Never move the board**, and re-run the check after anything physical (Step 3).

6. **If the aim is wrong, move the OBJECT, not the camera poles.** All three cameras share one
   frame, so touching a pole invalidates the extrinsics and everything fitted against them —
   a 15-minute rig wave plus a re-fit, minimum. Sliding the object is free and changes nothing
   that is calibrated. `scripts/rig_tracking/place_object_preview.py` is the live window for
   doing it: hold the rig in poke position and slide the object until every tile reads OK.

7. **Two takes per object**, recorded back to back with the scene untouched — same glued
   object, same board, one Polycam scan, one registration, one template. Only the poke
   recording differs, so the second take costs one capture and one tracking run, not a second
   pipeline.

---

## Before you start — the 60-second decision

**Is the object secured to the table?** Glue, tape or putty underneath.

This is not a detail. `mark_anchor_region.py` ships the object's bottom vertices as *"glued to
the table — the Dirichlet boundary for a deformation solve"*. If nothing is glued, that
boundary is a fiction and your collaborator will solve against it. An unsecured object also
slides and tips when poked, which records rigid-body motion as deformation.

Secure it **before** the scan, because the scan has to match where the object actually sits
during the poke. If you secure it afterwards it will shift a few millimetres and the scan is
stale.

---

## Step 1 — Aim the cameras (~10 min)

```bash
python3 scripts/rig_tracking/check_aim.py --output-dir logs/<DATE> --label aim
```

### Where to point each camera

Each camera has to see **the marker board and the object in the same frame**, because the
board is what puts the object in world coordinates. Aim at a point **between the board and the
object**, not at either one. A camera centred on the object pushes the board to the frame edge
where its tags shorten and decode badly; a camera centred on the board gives you a small
object with weak tracking signal.

Also leave **headroom above the object** for the rig and your hand. If the rig leaves frame
during a poke you lose the pose on those frames.

### What to check

| what | target | c11 reference |
|---|---|---|
| board tags decoded | **all four, in all three cameras** | 4/4/4 |
| tag edge | ≥ 25 px | 47–67 px |
| tag margin from the frame edge | > 40 px | 42–166 px |
| object short side | ≥ 90 px | 116–148 px (plush), 89–98 px (toast) |

**The object bbox is measured by a saturation blob, and it is tuned for a saturated orange
plush.** For a pale object it will find only the most saturated patch and report FAIL on an
object that is genuinely large enough. Do not read the PASS/FAIL line alone — **open
`logs/<DATE>/aim.png` and confirm the magenta box is on the object.** If it is only on part of
it, re-run with a lower `--obj-min-saturation` (90 worked for a pale tan loaf, against the
default 140) and check the overlay again.

**Gate:** 4/4 tags in every camera, with margin. Re-aim now — this is the last moment it is
free.

---

## Step 2 — Polycam scan (~15 min)

Scan **the object and the whole marker board in one pass**. The board is how the scan gets
registered; a beautiful object scan with smeared tags is useless.

### Technique

- **Go slow.** The single biggest quality factor. Roughly 2–3 seconds per step around the
  object, not a walking pace.
- **Keep the distance even.** Pick a radius and hold it. Moving in and out changes the
  effective resolution per view and makes the reconstruction anisotropic.
- **Cover directions equally.** Walk a full circle, then a second circle at a different
  height. If you give one side twice the frames it will be sharper on that side and the fit
  cannot correct for it — a similarity has one scale, so unequal density becomes unequal
  error.
- **Low and level for the board**, higher and angled down for the object top. Both matter.
- **Extra passes on undersides and concave regions.** They are the first thing to melt.
- **Do not stop over the board.** Hovering there to "get the tags" blurs them. Steady
  continuous motion at an even distance is what resolves them.

### The tradeoff to know about

On the 2026-11-02 session the first scan registered well (4/4 tags) but reconstructed the
object 8 % oversized; the re-scan fixed the object but smeared two board tags down to a 3/4
decode. **Three tags is geometrically safe**, so prefer the object-faithful scan — but try to
get both, and do not sacrifice the board entirely.

Export **OBJ + MTL + textures** to `data/meshes/<DATE>_<Object>_<NN>/`.

### What good looks like

After Step 4 runs the detector, the printed board geometry is a free scale check against the
calipered truth (64.0 mm tags; 84 / 124 / 149.77 mm pitch).

| | a good scan | a poor scan |
|---|---|---|
| tag edge | 62.6–64.0 mm (~1 % short) | 60.3 mm (5.6 % short) |
| spread across directions | < 1 % | 2–4 % |

A uniformly short scan is fine — the registration absorbs one global scale exactly. **Spread
between directions is what it cannot absorb**, and that is what uneven scanning causes.

---

## Step 3 — Did a pole move? (~1 min, do it every time)

```bash
python3 scripts/rig_tracking/check_aim.py --output-dir logs/<DATE> --label aim_after
python3 scripts/rig_tracking/compare_aim.py --dir logs/<DATE> \
    --reference aim --current aim_after
```

**Run this after the scan, and again after anything physical** — measuring with a ruler,
reaching across the table, bumping the bench.

| median shift | meaning |
|---|---|
| sub-pixel | nothing moved. Reuse the extrinsics. |
| a few px | a real nudge — **re-fit the extrinsics** |
| tens of px | a pole was knocked — re-fit, and check the object did not move too |

The tool only watches the **board**. To check the **object** did not move, compare its
saturation-blob centroid between the two stills — under ~1 px is quiet.

---

## Step 4 — Extrinsics (~15 min, skip if nothing moved)

If Step 3 was sub-pixel, reuse `scripts/rig_tracking/data/fitted_extrinsics.json` and skip to
Step 5. Otherwise, see `PIPELINE.md` Stage 1.

Waving the rig: **slow, through the whole working volume, keeping ≥2 of its 3 tags visible to
each camera.** A single tag cannot resolve the planar flip, and that ambiguity contaminated
every early round of this project.

**Gate:** loop closure < ~6 mm before redistribution (c11: 3.8 mm / 0.35°).

---

## Step 5 — Static registration capture (~2 min)

~20 s, scene static, **rig out of frame**, all three cameras seeing the board, depth on.

Stand back from the table while it records. Afterwards the gate checks that board-tag centres
drifted sub-pixel across the recording and that zero rig tags were seen.

---

## Step 6 — Measure the object with a ruler (~2 min)

The only truly external reference in the whole pipeline. Do not skip it.

**Hold the ruler vertically beside the object — do not touch or lean on it.** It is secured
and the template will be fitted to where it sits.

Measure and **write down which you measured**:

- **Height**: table surface → the highest point.
- **Length and width**: at the **widest cross-section**, not the base footprint.

That distinction caused a false alarm on the 2026-11-02 session. The operator measured "about
94 × 55.5 mm" at the base; two independent reconstructions and the depth sensor all read
~102 × 61 mm at the widest point, and chasing the apparent 8 % disagreement cost real time.
**An object that bulges above the table has two different widths. Say which one you took.**

---

## Step 7 — Poke capture (~20 min)

```bash
cd scripts/tactile_sensor && ./run_tactile.sh --restart --label <OBJ>   # --restart ALWAYS
```

`xela_server` has no websocket retry, and a stale one silently cost the C9 session its
tracking twice. Restart it even when it looks alive.

### Protocol

| phase | what to do |
|---|---|
| **first 60 s** | Hold the rig **still, in frame, not touching the object, not resting on the table.** This is the force baseline the exporter needs. |
| **then** | **5 pokes.** Each: approach, press straight down, hold ~3 s, release, pause ~3 s. |
| **end** | Press `q` in a camera window. |

### Technique

- **Keep the tube vertical** and brace both elbows on the table. At least 2 cameras need at
  least 2 of the rig's 3 tags; single-tag poses are the ~100 %-ambiguous planar case.
- **Vary where you poke.** Different spots give your collaborator a compliance contrast, and
  the audit checks that indentation orders by compliance.
- **Do not set the rig down on the table while recording.** `contact_flag` used to be
  force-only, and a set-down registered as the largest "contact" in the session. The proximity
  criterion now catches it, but it still costs you frames.
- **A slow-recovering object is fine.** Hold as long as you like and pause as long as you
  need between pokes — the poke boundaries come from the force trace, not from the protocol
  timing. Long holds cost nothing.

Then — **mandatory** — re-solve the poses jointly:

```bash
~/.sam2_venv/bin/python scripts/rig_tracking/refuse_session_poses.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> --write
```

### Gate

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage5_capture_gate.py \
    --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \
    --expect-pokes 5 --output logs/<DATE>/stage5_gate.json \
    --plot logs/<DATE>/force_trace.png
```

Tell it **how many pokes you actually did** — it resolves the contact threshold against your
count, and prints the exact `--contact-threshold` and `--contact-max-distance` to use next.

| gate | target |
|---|---|
| clean force runs | matches your count |
| baseline before first poke | ≥ 45 s |
| rig pose solved | > 90 % of frames |
| **in-hold** axis scatter p90 | < ~8° |

**Read the in-hold number, not the session-wide one.** Session-wide scatter also counts you
repositioning the tube between pokes; on the 2026-11-02 session it read 8.10° against an 8°
gate while the poses were in fact fine (2.25–3.19° in-hold).

---

## Step 8 — Template and tracking (~45 min, mostly unattended)

Commands in `PIPELINE.md` Stages 4 and 6. Two things need your judgement:

**The Stage 4 template gate** compares the template against your ruler *and* against depth:

```bash
~/.sam2_venv/bin/python scripts/capture_gates/stage4_template_gate.py \
    --template data/meshes/<DIR>/plush_template_world.obj \
    --table-plane logs/<DATE>/table_plane.json \
    --ruler-height-mm <H> --ruler-length-mm <L> --ruler-width-mm <W> \
    --session scripts/rig_tracking/data/static_registration_<DATE> \
    --output logs/<DATE>/stage4_gate.json
```

If it fails, **re-scan now** rather than later — it is 25 minutes, versus discovering it in
the package. And re-run Step 3 afterwards: scanning risks bumping a pole.

Reading a failure:

| symptom | meaning |
|---|---|
| template disagrees with the ruler **and** with depth | the scan is wrong — re-scan |
| template agrees with depth, both differ from the ruler | suspect the ruler's definition (Step 6) |
| large max-vs-modal spread | ragged top from a low-texture surface — scan that surface slower |

**Tracking** then runs unattended. Use `--trim-leading-still 3.0` on `run_cotracker.py` to
skip most of the baseline hold — it keeps 3 s of lead-in so the approach stays visible, and
never trims between pokes.

---

## Step 9 — Package and audit (~20 min)

```bash
~/.sam2_venv/bin/python scripts/sparse_tracking/verify_package.py --package <PKG>
~/.sam2_venv/bin/python scripts/capture_gates/stage7_audit.py \
    --package <PKG> --session scripts/rig_tracking/data/static_registration_<DATE> \
    --pokes logs/<DATE>/stage5_gate.json --output logs/<DATE>/stage7_audit.json
```

**`verify_package` at 25/26 is normal.** The failing check is a saturation test that divides
by the frame-wide mean, which includes the object; the accepted reference delivery
`c11_poke_v1` fails the same check. `stage7_audit.py` measures the same thing against the
**table** instead, which is the honest version.

**The audit is the acceptance**, not the check count:

| gate | target |
|---|---|
| contact points above the table | ≥ 99 % |
| contact points near the template | ≥ 99 % |
| tracked points inside the object silhouette | ≥ 95 % |

Finally, open `logs/<DATE>/<OBJ>_tracking.html` and confirm the tactile point, force arrows
and contact flag are actually there. If the tactile point is missing, `tactile_pose` was
nulled instead of deleted when the export session was built.

---

## Quick reference — what each number means

| number | source | what it catches |
|---|---|---|
| `compare_aim` shift | board tags in two stills | a camera or the board moved |
| extrinsics loop closure | three pairwise fits | the rig model is wrong |
| **world scale `k`** | calipered board pitch | a uniformly mis-scaled world — **nothing else catches this** |
| tabletop vs board plane | registered scan | the registration is tilted or offset |
| **template vs ruler and depth** | external + independent sensor | the scan rebuilt the object wrong |
| in-hold axis scatter | joint poses during a hold | pose noise, separated from real motion |
| contact points above/near | package + table plane | contact events that are not on the object |
| indentation vs compliance | package + depth | a lever-arm or vertical-scale error |

The three **physical** rulers — the calipered riser block, your ruler against the object, and
the board's calipered 84/124 mm pitch — are the only measurements fitted to nothing. A
reprojection error computed through the model that generated the data proves nothing; that
specific mistake has cost this project three sessions.
