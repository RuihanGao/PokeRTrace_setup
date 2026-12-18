"""Shared loaders and estimators for the per-stage capture gates.

Every gate in this directory needs some subset of: the session's rows, the fitted table
plane, a world-frame depth cloud, a template mesh, and a frame aligned to the table. Those
were re-derived ad hoc in every one-off diagnostic during the 2026-11-02 YellowToast session;
the re-derivations are what this module exists to stop.

Two estimators live here because getting them wrong silently changed a verdict during that
session, and the reasoning should not have to be rediscovered:

* `modal_surface` -- find a flat surface by its own dominant histogram mode, not by averaging
  a box. Selecting "within 25 mm of the plane, inside a 0.26 m box around the board" pulled in
  the aluminium frame rails and reported the tabletop at +1.87 mm with a 4.6-8.5 mm std. The
  std was the tell: a flat table measured by either sensor should be well under a millimetre
  of spread. The modal estimator put the same surface at +0.10 mm.

* `trimmed_extent` -- measure a dimension with the SAME trim on both sides of any comparison.
  Comparing a 1%-trimmed depth statistic against an untrimmed template statistic overstated a
  template error roughly threefold, because photogrammetric meshes carry a tail of stray
  vertices (melt skirt at the table contact, floaters above the top).
"""
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.append(os.path.join(ROOT, 'scripts', 'rig_tracking'))
sys.path.append(os.path.join(ROOT, 'scripts', 'scene_mesh'))

NON_CAMERA_META_KEYS = ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')

# Depth reads bare wood this far above the board-fitted plane (measured 2026-11-02 over
# ~900k points at 200-300 mm from the board centre). Subtract it before comparing a
# depth-measured height against anything else. Closer in than ~120 mm the figure rises to
# ~+5.9 mm because that region is the printed paper, where stereo biases on the high-contrast
# tags -- so never calibrate this on the board itself.
DEPTH_BIAS_MM = 0.9


# --------------------------------------------------------------------------- loading


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_rows(session_dir):
    """Every manifest row, in file order."""
    path = os.path.join(session_dir, 'manifest.jsonl')
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_obj_verts(path):
    """(N,3) vertex array from an OBJ, ignoring everything else."""
    return np.asarray([[float(x) for x in line.split()[1:4]]
                       for line in open(path) if line.startswith('v ')])


def table_plane(path):
    """(normal, d) for the `n . x + d = 0` convention the pipeline writes."""
    pl = load_json(path)
    return np.asarray(pl['normal'], dtype=float), float(pl['d'])


def heights_mm(points, normal, d):
    """Signed height above the table plane, in millimetres."""
    return (np.asarray(points, dtype=float) @ normal + d) * 1000.0


def table_axes(normal):
    """Two orthonormal in-plane axes, for measuring footprints."""
    e1 = np.array([1.0, 0.0, 0.0])
    e1 = e1 - normal * (e1 @ normal)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(normal, e1)


def depth_cloud(session_dir, stride=40, skip_leading=20, min_depth=0.05, max_depth=3.0):
    """World-frame points from the session's recorded depth, every `stride`-th row.

    Depth is the pipeline's one camera-side measurement that takes no part in the
    board-corner similarity fit, so it is the independent check on anything that fit
    produced. `skip_leading` steps past the auto-exposure/white-balance opening frames.
    """
    import mesh_align as ma
    import rig_fusion as rf

    meta = load_json(os.path.join(session_dir, 'camera_meta.json'))
    serials = [k for k in meta if k not in NON_CAMERA_META_KEYS]
    transforms = rf.build_world_transforms(
        rf.parse_fitted_extrinsics(meta['fitted_extrinsics']), serials[0], serials)

    chunks = []
    for row in load_rows(session_dir)[skip_leading::stride]:
        for serial, rel in (row.get('depth_paths') or {}).items():
            if rel is None or serial not in transforms:
                continue
            calib = meta[serial]
            depth_m = ma.load_depth_m(os.path.join(session_dir, rel), calib['depth_scale'])
            intr = calib['depth_intrinsics']
            pts = ma.backproject_depth_to_points(
                depth_m, intr['fx'], intr['fy'], intr['ppx'], intr['ppy'],
                min_depth=min_depth, max_depth=max_depth)
            if len(pts):
                R, t = transforms[serial]
                chunks.append(ma.apply_similarity(pts, 1.0, R, t))
    if not chunks:
        raise ValueError(f'no depth frames under {session_dir} -- '
                         'was the session recorded with --enable-depth?')
    return np.concatenate(chunks)


# --------------------------------------------------------------------------- estimators


def modal_surface(h_mm, lo=-25.0, hi=25.0, bin_mm=0.5, keep_mm=3.0,
                  rival_frac=0.75, thin_mm=0.75):
    """(median, n, std, peak) of the dominant flat population in `h_mm`.

    Robust to any amount of raised clutter -- rails, cables, the object itself -- as long as
    the surface of interest is the single largest flat population in the band, which a bare
    tabletop is by a wide margin. See the module docstring for why averaging a box is not.

    "Largest flat population", not "densest bin". Those differ when the band also holds a
    THICK population with more total points: spread over several millimetres it can still win
    the single densest 0.5 mm bin. On BrownSandwich (2026-11-09) a Polycam artefact 16-22 mm
    below the real desk -- 5073 vertices over an 8 mm spread, which depth confirmed does not
    exist, 0 of 579188 points -- beat the true tabletop by **two counts**, putting the
    registered table 16.6 mm low inside a 200 mm radius while the same estimator read +0.3 mm
    at 300 mm on a superset of the same points.

    So among peaks of comparable density (within `rival_frac` of the densest), take the most
    CONCENTRATED: the fraction of a peak's +/-`keep_mm` core that falls within +/-`thin_mm` of
    it. A tabletop is a thin sheet and scores high; a thick blob cannot. Peaks far below
    `rival_frac` are never considered, so a sparse-but-thin whisker cannot hijack the estimate.

    Re-pinned against every run that had published a number before changing the rule, as
    GATES.md requires: `logs/20261109/bs_repin_modal_surface.py` replays both rules over c11,
    YellowToast v2 and YellowPuff. The old rule reproduces each recorded figure exactly and
    the new one moves no verdict -- largest shift 0.25 mm against a 1 mm gate. Note the
    published radius is not always 200 mm (YellowToast's quoted -0.25 mm is its 120 mm
    reading), which is itself a trap when pinning.
    """
    sel = h_mm[(h_mm > lo) & (h_mm < hi)]
    if sel.size < 30:
        return None, 0, None, None
    counts, edges = np.histogram(sel, bins=np.arange(lo, hi + bin_mm, bin_mm))
    if counts.max() == 0:
        return None, 0, None, None

    rivals = np.flatnonzero(counts >= rival_frac * counts.max())
    best_peak, best_score = None, -1.0
    for i in rivals:
        p = 0.5 * (edges[i] + edges[i + 1])
        wide = int(np.count_nonzero(np.abs(sel - p) < keep_mm))
        if wide == 0:
            continue
        narrow = int(np.count_nonzero(np.abs(sel - p) < thin_mm))
        score = narrow / wide
        if score > best_score:
            best_peak, best_score = p, score

    peak = best_peak if best_peak is not None else \
        0.5 * (edges[counts.argmax()] + edges[counts.argmax() + 1])
    core = sel[np.abs(sel - peak) < keep_mm]
    return float(np.median(core)), int(core.size), float(core.std()), float(peak)


def modal_top(h_mm, frac=0.25, bin_mm=1.0):
    """Histogram mode of the upper `frac` of the height range.

    What a ruler laid across the top of an object actually reads: where the bulk of the top
    surface is, not where the single highest stray vertex of a photogrammetric mesh lands.
    Reported alongside the max rather than instead of it -- the published gate convention is
    the max (see `stage4_template_gate`), and the SPREAD between them is itself the signal
    for how ragged the reconstruction is.
    """
    sel = h_mm[h_mm > h_mm.max() - frac * (h_mm.max() - h_mm.min())]
    if sel.size < 2:
        return float(h_mm.max())
    counts, edges = np.histogram(sel, bins=np.arange(sel.min(), sel.max() + bin_mm, bin_mm))
    return float(0.5 * (edges[counts.argmax()] + edges[counts.argmax() + 1]))


def mesh_is_watertight(path):
    """True if the mesh is closed. Open3D's `compute_signed_distance` only defines a SIGN on a
    watertight mesh, and every template this project has shipped is open -- so this is the
    precondition any signed-distance reading must state (Known Issue 25)."""
    import open3d as o3d
    return bool(o3d.io.read_triangle_mesh(str(path)).is_watertight())


def object_axis(verts, normal):
    """In-plane centroid of a template's vertices: the object's vertical axis."""
    e1, e2 = table_axes(normal)
    v = np.asarray(verts, dtype=float)
    return np.array([v @ e1, v @ e2]).mean(axis=1)


def envelope_containment(points, verts, normal, d, radius_pct=95.0, height_tol_mm=0.0):
    """Fraction of `points` inside the object's height range AND its footprint radius.

    **The sign-free way to judge whether a contact tip is in the object** (Known Issue 25).
    `compute_signed_distance` against `plush_template_world.obj` returns an ARBITRARY sign,
    because that mesh is not watertight -- `is_watertight()` is False for `c11_poke_v1`,
    `YellowToast_poke_v2`, both `YellowPuff` takes and both `BrownSandwich` takes, i.e. every
    package shipped so far. On YellowPuff it put the tip 25 mm *outside* an object it was well
    inside, and a KD-tree nearest-neighbour to a depth *surface* cloud agreed with it because
    that measure has the identical blind spot: the same distance inside or outside.

    Height and radius have no such blind spot. A tip low in the object's own height range and
    well within its own footprint radius is inside it, whatever a signed distance says.

    `radius_pct` rather than the max, because a photogrammetric template carries a skirt of
    stray vertices at the table contact that inflates the maximum footprint.

    Returns `(fraction_inside, detail)`.
    """
    P = np.asarray(points, dtype=float)
    V = np.asarray(verts, dtype=float)
    if P.ndim == 1:
        P = P[None, :]
    e1, e2 = table_axes(normal)
    axis = object_axis(V, normal)

    hv = heights_mm(V, normal, d)
    rv = np.linalg.norm(np.stack([V @ e1, V @ e2], axis=1) - axis, axis=1) * 1000.0
    h_lo, h_hi = float(hv.min()), float(hv.max())
    r_max = float(np.percentile(rv, radius_pct))

    hp = heights_mm(P, normal, d)
    rp = np.linalg.norm(np.stack([P @ e1, P @ e2], axis=1) - axis, axis=1) * 1000.0
    inside = ((hp >= h_lo - height_tol_mm) & (hp <= h_hi + height_tol_mm) & (rp <= r_max))

    pct = lambda a, q: float(np.percentile(a, q)) if len(a) else float('nan')  # noqa: E731
    detail = {
        'n': int(len(P)),
        'fraction_inside': float(inside.mean()) if len(P) else float('nan'),
        'height_mm': {'p05': pct(hp, 5), 'median': pct(hp, 50), 'p95': pct(hp, 95)},
        'radius_mm': {'p05': pct(rp, 5), 'median': pct(rp, 50), 'p95': pct(rp, 95)},
        'object': {'height_mm': [h_lo, h_hi], 'radius_p95_mm': r_max,
                   'radius_pct_used': radius_pct},
    }
    return detail['fraction_inside'], detail


def trimmed_extent(xy, trim_pct=1.0):
    """(long, short) extent of an in-plane point set along its own principal axes.

    Principal axes, so an object lying diagonally is not reported as a square. The SAME
    `trim_pct` must be used on every source being compared -- that is the whole point.

    **Degenerate on a square footprint.** When the two principal variances are equal the SVD
    axes are arbitrary, so a square reads along whatever diagonal the solver happened to
    return -- up to sqrt(2) too large. CheeseBlock (2026-11-09, a 70 mm cube) reported
    87.2 x 81.3 mm against a 70 mm ruler for exactly this reason. Use `min_area_extent` as
    the companion measure whenever the object is not clearly elongated.
    """
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 3:
        return None, None
    centred = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt.T
    lo, hi = trim_pct, 100.0 - trim_pct
    return (float(np.percentile(proj[:, 0], hi) - np.percentile(proj[:, 0], lo)),
            float(np.percentile(proj[:, 1], hi) - np.percentile(proj[:, 1], lo)))


def min_area_extent(xy):
    """(long, short, angle_deg) of the minimum-area bounding rectangle of an in-plane set.

    Rotation invariant AND non-degenerate on a square, which is what `trimmed_extent`'s
    principal axes are not. This is the statistic to compare against a ruler laid along the
    object's own faces: it answers "how big is it", where an axis-aligned or principal-axis
    extent on a rotated square partly answers "how is it turned".

    On CheeseBlock's template this read 69.4 x 64.6 mm against a 70 x 70 mm ruler, while the
    principal-axis extent read 87.2 x 81.3 mm on the same points.

    No trim parameter: `cv2.minAreaRect` is a hull operation, so a trim would not have the
    percentile meaning it has in `trimmed_extent`. Outliers must be removed before calling.
    """
    import cv2
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) < 3:
        return None, None, None
    (_, _), (w, h), angle = cv2.minAreaRect(xy.reshape(-1, 1, 2))
    return float(max(w, h)), float(min(w, h)), float(angle)


# --------------------------------------------------------------------------- reporting


class Gate:
    """Accumulates PASS/FAIL lines and exits non-zero if any hard check failed.

    `warn` records a measurement that is outside its reference band but has a documented
    benign explanation -- it prints and is carried into the caveats, but does not fail the
    gate. The distinction exists because this project has both a check that fails on good
    data (`verify_package`'s saturation gate, which the accepted reference delivery also
    fails) and a history of accepting a package on a check count alone.
    """

    def __init__(self, title):
        self.title = title
        self.rows = []
        self.failed = False

    def check(self, ok, label, detail='', hard=True):
        if not ok and hard:
            self.failed = True
        self.rows.append(('PASS' if ok else ('FAIL' if hard else 'WARN'), label, detail))
        return ok

    def warn(self, ok, label, detail=''):
        return self.check(ok, label, detail, hard=False)

    def note(self, label, detail=''):
        self.rows.append(('--', label, detail))

    def report(self):
        print(f'\n=== {self.title} ===')
        for status, label, detail in self.rows:
            print(f'  {status:<5} {label}')
            for line in str(detail).splitlines():
                if line.strip():
                    print(f'        {line}')
        verdict = 'FAILED' if self.failed else 'passed'
        print(f'  -> {self.title}: {verdict}')
        return 1 if self.failed else 0
