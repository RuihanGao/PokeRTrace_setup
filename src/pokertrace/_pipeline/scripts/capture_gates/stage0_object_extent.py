"""Stage 0 gate: is the object big enough in frame, measured on a channel that separates it?

`check_aim.py`'s object arm answers this question with an HSV blob whose mask is
`(sat > S) & (val > V_min) & (hue < H_max)` -- it assumes a **saturated object on pale
wood** and has **no upper bound on value**. That premise holds for a yellow plush on blond
wood and inverts on a brown one. BrownBird (2026-11-20) measured S 64-98 against a table at
S 76-116 and V 91-102 against a table at V 123-159: *less* saturated and *darker* than the
surface it sits on. The arm is then not mis-tuned, it is **inapplicable** -- and the
prescribed `--obj-min-saturation` sweep is worse than useless, because lowering the
threshold admits the **tabletop** before it admits the object, producing a large box and a
confident false PASS.

So this gate does three things the arm cannot:

1. **Measures the separation first**, object vs table, as medians inside two hand-placed
   boxes in the *same frame*. Absolute HSV is not comparable across cameras or across a
   session -- white balance drifts by ~30 units of R-B over the opening minute and differs
   between the three cameras (CLAUDE.md Known Issues 19 and 33) -- so the only honest
   comparison is a ratio within one frame.

2. **Picks the discriminating channel on evidence**, and handles both directions. If the
   object is darker than the table the mask takes `V < cap`; if brighter, `V > floor`.
   Either way the bound sits at the **midpoint** of the two medians, which deliberately cuts
   the object's own extreme tail -- so the reported extent is a **lower bound**, the safe
   direction for a ">= 90 px" requirement.

3. **Constrains the extent to a hand-drawn ROI**, which is immune to the two failure modes
   that wrecked the unconstrained measurement. A dark object merges with background darkness
   that runs off the frame edge, the merged blob is rejected as a border blob, and a stray
   interior highlight wins by default: on BrownBird's `104122064169` the bird's own 24 377 px
   blob touched the border and a **502 px clamp** was reported as the object. The gate still
   reports the unconstrained blob alongside, so that trap is visible rather than hidden.

**The ROI is the assumption this gate rests on, so it is printed, drawn on the overlay, and
checked.** If the measured extent runs to the edge of the ROI, the ROI was too tight and the
number is clipped -- `roi_clipped` says so. Yesterday's published 108 x 170 px for
BrownBird_Sitting was clipped in exactly this way (170 == the ROI's full height) and is
therefore a lower bound on a lower bound.

**Always look at the overlay.** CLAUDE.md Known Issue 30: never take a cluster on faith.

Usage:
    python3 scripts/capture_gates/stage0_object_extent.py \\
        --dir logs/<DATE> --label <stem> \\
        --object-roi 104122064031 200 235 380 330 \\
        --table-roi  104122064031 100 360 220 430 \\
        ... (one pair per camera) ... \\
        --output logs/<DATE>/<obj>_object_extent.json \\
        --overlay logs/<DATE>/<obj>_object_extent.png

Runs under the **venv** or system python -- it needs only cv2 and numpy.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

MIN_OBJECT_PX = 90          # check_aim's DEFAULT_MIN_OBJECT_PX, so the bar is unchanged
VALUE_FLOOR = 60            # below this is shadow, not object  (pinned on BrownBird 2026-11-20)
MIN_SATURATION = 40         # drops the grey aluminium rails and the white board paper
MAX_HUE = 30                # warm materials: wood, fur, skin. Not a tight object constraint.
HUE_SEP_MIN = 20            # circular hue distance (of 90 max) at which hue beats value.
                            # BrownBird separates by 3-6 and must fall through to value;
                            # Cow separates by ~84 and must not be judged on value at all.
NEUTRAL_SAT_FLOOR = 15      # hue-mode floors: only exclude pixels too grey or too dark for
NEUTRAL_VALUE_FLOOR = 15    # hue to carry information. They do NOT discriminate -- hue does.
SERIALS = ('104122064031', '104122064169', '145522066514')


def median_hsv(bgr, box):
    """Median H/S/V inside (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    patch = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return [int(np.median(patch[:, :, c])) for c in range(3)]


def value_band(object_v, table_v):
    """The value band that separates object from table, as (lo, hi) with the bound at the
    midpoint of the two medians.

    Returns the direction too, because which way it goes is the finding -- on a pale object
    `check_aim`'s own mask is right and this gate should agree with it; on a dark one the
    relationship inverts and no setting of `--obj-min-saturation` can express it.
    """
    mid = (object_v + table_v) / 2.0
    if object_v < table_v:
        return {'direction': 'darker', 'lo': float(VALUE_FLOOR), 'hi': mid,
                'cap': round(mid, 1)}
    return {'direction': 'brighter', 'lo': mid, 'hi': 256.0, 'cap': round(mid, 1)}


def hue_separation(object_h, table_h):
    """Circular distance between two OpenCV hues (0-179, so one turn is 180)."""
    d = abs(int(object_h) - int(table_h)) % 180
    return min(d, 180 - d)


def channel_rule(object_hsv, table_hsv, hue_sep_min=HUE_SEP_MIN, max_hue=MAX_HUE):
    """Which channel actually separates this object from this table.

    Three regimes have now been met on this rig, and each defeats the previous one's rule:

    * **warm, saturated object on pale wood** (c11, YellowToast) -- `check_aim`'s own
      assumption; value works.
    * **warm, uniformly DARK object** (BrownBird, 2026-11-20/21) -- saturation inverts and its
      sign is not even stable across cameras, but value separates on every camera
      (dV -69/-72/-87). The value band handles it.
    * **neutral/cool object that STRADDLES the table in value** (Cow, 2026-11-21) -- a glossy
      white-and-black toy on blond wood: 26-34 % of it is BRIGHTER than the tabletop and
      another 29-38 % is much darker, so no single midpoint value bound can contain it. What
      does separate is HUE: the cow reads 101-116 against a table at 10-12. Note this is the
      regime `check_aim` gets exactly backwards -- its mask requires `hue < 30`, i.e. it
      selects the warm TABLE and excludes the object, which is why it returned a 0x0 box.

    So pick on evidence. A large circular hue distance means hue discriminates and the value
    band must be left wide (or a bimodal object gets cut in half). Otherwise fall back to the
    value band with the legacy warm-hue constraint, which is the path pinned by the
    BrownBird_Sitting regression.
    """
    sep = hue_separation(object_hsv[0], table_hsv[0])
    band = value_band(object_hsv[2], table_hsv[2])
    if sep >= hue_sep_min:
        # In hue mode the saturation and value floors must be RELAXED, because both were
        # written for a warm saturated object and on a neutral one they cut the object itself.
        # Measured on Cow: the black patches read V 30-61 against VALUE_FLOOR 60, and on
        # 145522066514 the white body reads S 42 against MIN_SATURATION 40 -- so half of it
        # fell below the floor and only a scrap of the object survived. Worse, on that camera
        # the object is LESS saturated than the table (42 vs 66), so a saturation floor has
        # the wrong sign. Here the floors exist only to drop pixels too dark or too grey for
        # hue to mean anything, not to discriminate.
        return {'channel': 'hue', 'hue_separation': sep,
                'hue_center': int(object_hsv[0]), 'hue_halfwidth': sep / 2.0,
                'min_saturation': NEUTRAL_SAT_FLOOR, 'value_floor': NEUTRAL_VALUE_FLOOR,
                'value_band': {'direction': 'wide', 'lo': float(NEUTRAL_VALUE_FLOOR),
                               'hi': 256.0, 'cap': None},
                'midpoint_value_band': band}
    return {'channel': 'value', 'hue_separation': sep,
            'hue_center': None, 'hue_halfwidth': None,
            'legacy_max_hue': max_hue, 'value_band': band, 'midpoint_value_band': band}


def object_mask(bgr, rule, min_saturation=MIN_SATURATION, max_hue=MAX_HUE):
    """Binary mask of the object. `rule` is a channel_rule(), or a bare value band."""
    if 'channel' not in rule:                      # bare band -- legacy call shape
        rule = {'channel': 'value', 'value_band': rule, 'legacy_max_hue': max_hue}
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[:, :, i].astype(int) for i in range(3))
    band = rule['value_band']

    if rule['channel'] == 'hue':
        # circular band around the object's own hue
        d = np.minimum(np.abs(hue - rule['hue_center']) % 180,
                       180 - (np.abs(hue - rule['hue_center']) % 180))
        hue_ok = d <= rule['hue_halfwidth']
        sat_floor = rule.get('min_saturation', NEUTRAL_SAT_FLOOR)
    else:
        hue_ok = hue < rule.get('legacy_max_hue', max_hue)
        sat_floor = min_saturation

    mask = ((sat > sat_floor) & hue_ok
            & (val > band['lo']) & (val < band['hi'])).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def roi_extent(mask, roi):
    """Extent of the mask inside the ROI, and whether it is clipped by the ROI itself."""
    x0, y0, x1, y1 = roi
    sub = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if not len(xs):
        return None
    xmin, xmax, ymin, ymax = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = xmax - xmin + 1, ymax - ymin + 1
    clipped = (xmin == 0 or ymin == 0
               or xmax == (x1 - x0 - 1) or ymax == (y1 - y0 - 1))
    return {
        'width_px': w,
        'height_px': h,
        'min_side_px': min(w, h),
        'pixels': int(len(xs)),
        'bbox_in_frame': [x0 + xmin, y0 + ymin, w, h],
        'roi_clipped': bool(clipped),
    }


def largest_interior_blob(mask):
    """The unconstrained measurement, reported so the border-blob trap stays visible."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape[:2]
    best, best_area, rejected = None, -1, 0
    for k in range(1, n):
        x, y = int(stats[k, cv2.CC_STAT_LEFT]), int(stats[k, cv2.CC_STAT_TOP])
        bw, bh = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
        area = int(stats[k, cv2.CC_STAT_AREA])
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            if area > 1000:
                rejected = max(rejected, area)
            continue
        if area > best_area:
            best, best_area = {'bbox': [x, y, bw, bh], 'area_px': area,
                               'min_side_px': min(bw, bh)}, area
    return best, rejected


def inset(box, frac=0.25):
    """A central sub-box, used to sample the object's own colour.

    The extent ROI is deliberately generous -- it has to contain the whole object plus slack
    -- so it also contains tabletop. Taking the object's median colour over it would drag
    that median toward the table and raise the midpoint bound, admitting more table: the
    measurement would corrupt its own threshold. Sample the middle instead.
    """
    x0, y0, x1, y1 = box
    dx, dy = int((x1 - x0) * frac), int((y1 - y0) * frac)
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def score_camera(bgr, object_roi, table_roi, min_object_px=MIN_OBJECT_PX,
                 min_saturation=MIN_SATURATION, max_hue=MAX_HUE, hsv_roi=None):
    hsv_roi = tuple(hsv_roi) if hsv_roi is not None else inset(object_roi)
    obj_hsv = median_hsv(bgr, hsv_roi)
    tab_hsv = median_hsv(bgr, table_roi)
    rule = channel_rule(obj_hsv, tab_hsv, max_hue=max_hue)
    band = rule['midpoint_value_band']
    mask = object_mask(bgr, rule, min_saturation, max_hue)
    ext = roi_extent(mask, object_roi)
    blob, rejected_area = largest_interior_blob(mask)

    inverted = (obj_hsv[1] < tab_hsv[1])   # less saturated than the table
    trap = bool(ext and blob and blob['area_px'] * 4 < ext['pixels'])

    return {
        'hsv': {'object': obj_hsv, 'table': tab_hsv},
        'deltas': {'dH': obj_hsv[0] - tab_hsv[0],
                   'dS': obj_hsv[1] - tab_hsv[1],
                   'dV': obj_hsv[2] - tab_hsv[2]},
        'saturation_inverted': bool(inverted),
        'channel': rule['channel'],
        'hue_separation': rule['hue_separation'],
        'rule': rule,
        'value_band': band,
        'object_roi': list(object_roi),
        'table_roi': list(table_roi),
        'roi_extent': ext,
        'unconstrained_blob': blob,
        'largest_rejected_border_blob_px': rejected_area,
        'border_blob_trap': trap,
        'min_object_px': min_object_px,
        'passed': bool(ext and ext['min_side_px'] >= min_object_px),
    }, mask


def render_overlay(bgr, result, mask, serial):
    vis = bgr.copy()
    tinted = vis.copy()
    tinted[mask > 0] = (0, 255, 0)
    vis = cv2.addWeighted(tinted, 0.30, vis, 0.70, 0)
    ox0, oy0, ox1, oy1 = result['object_roi']
    tx0, ty0, tx1, ty1 = result['table_roi']
    cv2.rectangle(vis, (ox0, oy0), (ox1, oy1), (0, 255, 255), 1)       # ROI, yellow
    cv2.rectangle(vis, (tx0, ty0), (tx1, ty1), (255, 255, 0), 1)       # table box, cyan
    ext = result['roi_extent']
    if ext:
        x, y, w, h = ext['bbox_in_frame']
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)   # extent, magenta
        label = f'{serial} {w}x{h} min={ext["min_side_px"]}'
        if ext['roi_clipped']:
            label += ' CLIPPED'
    else:
        label = f'{serial} no object pixels in ROI'
    cv2.putText(vis, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    return vis


def _roi_arg(values):
    serial, x0, y0, x1, y1 = values
    return serial, (int(x0), int(y0), int(x1), int(y1))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True, help='Directory holding the per-camera stills.')
    ap.add_argument('--label', required=True, help='Filename stem, e.g. a check_aim --label.')
    ap.add_argument('--serials', nargs='+', default=list(SERIALS))
    ap.add_argument('--object-roi', nargs=5, action='append', required=True,
                    metavar=('SERIAL', 'X0', 'Y0', 'X1', 'Y1'),
                    help='Generous box around the object. Repeat per camera.')
    ap.add_argument('--table-roi', nargs=5, action='append', required=True,
                    metavar=('SERIAL', 'X0', 'Y0', 'X1', 'Y1'),
                    help='Clean tabletop box, same frame. Repeat per camera.')
    ap.add_argument('--min-object-px', type=int, default=MIN_OBJECT_PX)
    ap.add_argument('--min-saturation', type=int, default=MIN_SATURATION)
    ap.add_argument('--max-hue', type=int, default=MAX_HUE)
    ap.add_argument('--output')
    ap.add_argument('--overlay')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    object_rois = dict(_roi_arg(v) for v in args.object_roi)
    table_rois = dict(_roi_arg(v) for v in args.table_roi)

    per_camera, panels = {}, []
    for serial in args.serials:
        path = os.path.join(args.dir, f'{args.label}_{serial}.png')
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f'missing still: {path}')
        if serial not in object_rois or serial not in table_rois:
            raise SystemExit(f'need --object-roi and --table-roi for {serial}')
        result, mask = score_camera(bgr, object_rois[serial], table_rois[serial],
                                    args.min_object_px, args.min_saturation, args.max_hue)
        per_camera[serial] = result
        panels.append(render_overlay(bgr, result, mask, serial))

    n_pass = sum(1 for r in per_camera.values() if r['passed'])
    inverted = [s for s, r in per_camera.items() if r['saturation_inverted']]
    traps = [s for s, r in per_camera.items() if r['border_blob_trap']]
    clipped = [s for s, r in per_camera.items()
               if r['roi_extent'] and r['roi_extent']['roi_clipped']]

    print(f'{"camera":<16}{"obj HSV":<16}{"table HSV":<16}{"dS":>5}{"dV":>5}'
          f'{"  rule":<18}{"extent":<14}{"min side":<11}verdict')
    print('-' * 112)
    for serial, r in per_camera.items():
        o, t = r['hsv']['object'], r['hsv']['table']
        ext = r['roi_extent']
        if r['channel'] == 'hue':
            band = f'H {r["rule"]["hue_center"]}+/-{r["rule"]["hue_halfwidth"]:.0f}'
        else:
            band = f'V{"<" if r["value_band"]["direction"] == "darker" else ">"}' \
                   f'{r["value_band"]["cap"]:.0f}'
        if ext:
            extent = f'{ext["width_px"]}x{ext["height_px"]}'
            if ext['roi_clipped']:
                extent += '*'
            side = str(ext['min_side_px'])
        else:
            extent, side = 'none', '--'
        print(f'{serial:<16}{str(o):<16}{str(t):<16}{r["deltas"]["dS"]:>5}'
              f'{r["deltas"]["dV"]:>5}{"  " + band:<18}{extent:<14}{side:<11}'
              f'{"PASS" if r["passed"] else "FAIL"}')
    print('-' * 112)
    hue_cams = [s for s, r in per_camera.items() if r['channel'] == 'hue']
    if hue_cams:
        print(f'HUE is the discriminating channel on {", ".join(sorted(hue_cams))} '
              f'(circular separation '
              f'{", ".join(str(per_camera[s]["hue_separation"]) for s in sorted(hue_cams))}) '
              f'-- a neutral/cool object on warm wood. check_aim requires hue < '
              f'{args.max_hue}, i.e. it selects the TABLE and excludes this object, so its '
              f'0x0 box is structural, not a tuning problem')
    print(f'requirement: min side >= {args.min_object_px} px '
          f'(check_aim DEFAULT_MIN_OBJECT_PX); the midpoint bound cuts the object\'s own '
          f'tail, so these are LOWER bounds')
    if inverted:
        print(f'SATURATION INVERTED (object less saturated than the table) on '
              f'{", ".join(sorted(inverted))} -- check_aim\'s object arm, verify_package\'s '
              f'saturation check and stage7_audit\'s saturation arm are all inapplicable '
              f'here; judge on-object by the SILHOUETTE arm (CLAUDE.md Known Issue 33)')
    if traps:
        print(f'BORDER-BLOB TRAP on {", ".join(sorted(traps))} -- the unconstrained blob is '
              f'less than a quarter of the ROI measurement, i.e. it is a stray highlight, '
              f'not the object')
    if clipped:
        print(f'ROI CLIPPED on {", ".join(sorted(clipped))} -- the extent runs to the edge '
              f'of the hand-drawn ROI, so it is clipped; widen the ROI to measure it')
    print(f'{n_pass}/{len(per_camera)} cameras see the object at >= {args.min_object_px} px')
    passed = n_pass == len(per_camera)
    print('PASS' if passed else 'FAIL')

    if args.overlay and panels:
        row1 = np.hstack(panels[:2]) if len(panels) >= 2 else panels[0]
        if len(panels) >= 3:
            row2 = np.zeros_like(row1)
            pw = panels[2].shape[1]
            row2[:, pw // 2:pw // 2 + pw] = panels[2]
            grid = np.vstack([row1, row2])
        else:
            grid = row1
        os.makedirs(os.path.dirname(os.path.abspath(args.overlay)), exist_ok=True)
        cv2.imwrite(args.overlay, grid)
        print(f'wrote {args.overlay} -- CHECK the magenta box is on the object')

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump({'per_camera': per_camera,
                       'verdict': {'n_pass': n_pass, 'n_cameras': len(per_camera),
                                   'saturation_inverted': sorted(inverted),
                                   'border_blob_trap': sorted(traps),
                                   'roi_clipped': sorted(clipped),
                                   'passed': bool(passed)}}, fh, indent=2)
        print(f'wrote {args.output}')

    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
