"""Generate the print-ready tabletop AprilTag board used for world-frame registration.

The repo already had a checkerboard generator (`generate_checkerboard.py`, for intrinsics)
but no generator for the 4-tag tabletop board that `scripts/scene_mesh/grid_pose.py` and
`mesh_align.py` solve against -- the original board was printed outside this repo and only
ever described by caliper measurements after the fact. This closes that gap so the printed
sheet and the solver's assumed geometry come from one source.

Layout (`grid_pose.py`'s documented grid frame G, origin at tag 10):

      ,-- orientation marker (solid black right-triangle) + border strip along the 10->11 edge
     /
    |_|  [10]   [11]        pitch_h = gap_h + tag_size   (short edge)
         [12]   [13]        pitch_v = gap_v + tag_size   (long  edge)

Three deliberate design choices, all of them reactions to real bugs in this project:

1. **Unequal horizontal/vertical gaps are enforced, not merely suggested.**  A *square*
   arrangement of 4 tags has 8 distance-preserving corner labellings; a rectangle has 4.
   `mesh_align.match_tag_groups_to_world` matches hand-picked mesh corner groups to world
   tag poses using pairwise centroid distances only, so it cannot tell those labellings
   apart -- on 2026-08-25 it silently chose a mirrored assignment and produced an
   upside-down registration whose residuals were, if anything, *better* than the correct
   fit's. Making the board clearly rectangular does not by itself remove the ambiguity
   (all 4 rectangle labellings preserve every pairwise distance exactly), but it does make
   the board's orientation readable by a human at a glance, which is what the real fix --
   passing `tag_ids` explicitly as `manual_tag_ids` -- depends on.

2. **A large, high-contrast, geometric orientation marker.**  Reading the printed tag-ID
   digits off a Polycam scan's torn/warped texture was tried and proved unreliable (see
   `_plans/2026-08-25_polycam_world_registration_pipeline_run.md`). A ~10 mm solid black
   triangle plus a thick border strip along the 10->11 edge survives scan tearing far
   better than small text. Convention, also printed on the sheet: **the triangle marks
   tag 10; tag 11 is along the short edge; tag 12 is along the long edge; 13 is diagonal.**

3. **A 50 mm printed reference line.**  Print scaling is silent and systematic: a sheet
   printed at 97% makes every world measurement 3% wrong with no error message anywhere.

Usage:
    python3 generate_apriltag_board.py --tag-mm 64 --gap-h-mm 20 --gap-v-mm 60 \
        --out-prefix ../data/apriltag_board_4tag_64mm_uiuc

Writes `<prefix>.pdf` (print this), `<prefix>.png` (preview) and `<prefix>.json` (the
geometry metadata, including an explicitly-null `measured_after_printing` field to fill in
with calipers -- see `--measured-tag-mm`).
"""
import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

DEFAULT_TAG_IDS = (10, 11, 12, 13)
DEFAULT_DICT = "DICT_APRILTAG_36h11"

# Direction, in tag 10's recovered frame, of one step RIGHT across the sheet and one step
# DOWN it. Measured on the real board 2026-10-05; mirrors grid_pose.BOARD_X_HAT/BOARD_Y_HAT,
# which is what the solver uses. The generator-test cross-checks the two agree.
GRID_X_HAT = (-1.0, 0.0, 0.0)   # one column to the right on the sheet = -x in G
GRID_Y_HAT = (0.0, 1.0, 0.0)    # one row down on the sheet        = +y in G

# Sheet layout constants (mm). The margin doubles as the AprilTag quiet zone and as the
# space the orientation marker lives in, so it is not purely cosmetic.
DEFAULT_MARGIN_MM = 20.0
MARKER_SIZE_MM = 12.0
BORDER_STRIP_MM = 4.0
CAPTION_H_MM = 26.0
REF_LINE_MM = 50.0


def tag_layout(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0, tag_ids=DEFAULT_TAG_IDS):
    """Pure geometry for the sheet: per-tag placement in board-local mm (y-up, origin at
    the board's bottom-left, i.e. tag 12's bottom-left corner) plus the tag centers
    expressed in `grid_pose.py`'s grid frame G.

    Grid frame G is tag 10's own local frame as recovered by the detector's
    `apply_generator_canonical_correction`. **Measured on the real printed board
    2026-10-05, all three cameras agreeing to ~1 mm: in that frame +X points LEFT across
    the sheet and +Y points DOWN it** (see `grid_pose.BOARD_X_HAT`/`BOARD_Y_HAT`). So for a
    sheet laid out `10 11 / 12 13` with tag 10 top-left, tag 11 sits at **negative** x in G
    and tag 12 at **positive** y.

    This is the opposite of what the module previously assumed on both axes, and getting it
    wrong is nearly invisible: every tag's own PnP stays sub-pixel, and only the multi-tag
    board fit blows up (733-801 px, board placed 4-13 cm away instead of 0.6-0.7 m).
    """
    if tag_mm <= 0:
        raise ValueError(f"tag_mm must be positive, got {tag_mm}")
    for name, gap in (("gap_h_mm", gap_h_mm), ("gap_v_mm", gap_v_mm)):
        if gap <= 0:
            raise ValueError(
                f"{name} must be positive (got {gap}) -- adjacent tags need a white quiet "
                "zone between them or no AprilTag detector will decode them")
    if abs(gap_h_mm - gap_v_mm) < 1e-9:
        raise ValueError(
            f"gap_h_mm == gap_v_mm == {gap_h_mm} would print a square board. A square "
            "4-tag arrangement has 8 distance-preserving corner labellings instead of 4, "
            "which is the configuration that produced the 2026-08-25 mirror-flipped "
            "registration. Choose clearly unequal gaps (e.g. 20 and 60).")

    tag_ids = list(tag_ids)
    if len(tag_ids) != 4:
        raise ValueError(f"expected exactly 4 tag ids, got {tag_ids}")

    pitch_h = gap_h_mm + tag_mm
    pitch_v = gap_v_mm + tag_mm
    board_w = pitch_h + tag_mm
    board_h = pitch_v + tag_mm

    # (row, col) in reading order: 10 11 / 12 13, with row 0 the TOP row on the sheet.
    placements = {tag_ids[0]: (0, 0), tag_ids[1]: (0, 1),
                  tag_ids[2]: (1, 0), tag_ids[3]: (1, 1)}

    tags = {}
    centers_g = {}
    for tag_id, (row, col) in placements.items():
        x0 = col * pitch_h
        y0 = (1 - row) * pitch_v  # y-up: row 0 is the upper row
        tags[tag_id] = {
            "row": row, "col": col,
            "x0_mm": x0, "y0_mm": y0,
            "cx_mm": x0 + tag_mm / 2.0, "cy_mm": y0 + tag_mm / 2.0,
        }
        # In G: +X points LEFT across the sheet, +Y points DOWN it (measured, see docstring),
        # so moving one column to the right is -x and one row down is +y.
        centers_g[tag_id] = [round(col * pitch_h * GRID_X_HAT[0] / 1000.0, 12),
                             round(row * pitch_v * GRID_Y_HAT[1] / 1000.0, 12),
                             0.0]

    orientation_marker = {
        "marks_tag_id": tag_ids[0],
        "shape": "right_triangle",
        "size_mm": MARKER_SIZE_MM,
        # Just outside the board's top-left corner, in the margin -- never inside a tag's
        # quiet zone.
        "x_mm": -MARKER_SIZE_MM - 2.0,
        "y_mm": board_h + 2.0,
        "border_strip_edge": f"{tag_ids[0]}->{tag_ids[1]}",
    }

    return {
        "tag_ids": tag_ids,
        "tag_mm": tag_mm,
        "gap_h_mm": gap_h_mm,
        "gap_v_mm": gap_v_mm,
        "pitch_h_mm": pitch_h,
        "pitch_v_mm": pitch_v,
        "board_w_mm": board_w,
        "board_h_mm": board_h,
        "tags": tags,
        "tag_centers_grid_frame_m": centers_g,
        "orientation_marker": orientation_marker,
    }


def board_metadata(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0, tag_ids=DEFAULT_TAG_IDS,
                   dictionary=DEFAULT_DICT, measured_tag_mm=None):
    """JSON-serializable record of what was printed, for the session log and for keeping
    `grid_pose.build_measured_grid_geometry`'s defaults honest.

    `measured_after_printing` is `None` until someone actually puts calipers on the printed
    sheet -- left explicitly null rather than defaulted to the nominal value so an
    unverified print is visible rather than silently assumed correct.
    """
    layout = tag_layout(tag_mm=tag_mm, gap_h_mm=gap_h_mm, gap_v_mm=gap_v_mm,
                        tag_ids=tag_ids)
    measured = None
    if measured_tag_mm is not None:
        scale = measured_tag_mm / tag_mm
        measured = {
            "measured_tag_mm": measured_tag_mm,
            "print_scale": scale,
            "effective_tag_size_m": measured_tag_mm / 1000.0,
            "effective_gap_h_m": gap_h_mm * scale / 1000.0,
            "effective_gap_v_m": gap_v_mm * scale / 1000.0,
        }
    return {
        "dictionary": dictionary,
        "tag_ids": layout["tag_ids"],
        "tag_size_m": tag_mm / 1000.0,
        "gap_h_m": gap_h_mm / 1000.0,
        "gap_v_m": gap_v_mm / 1000.0,
        "pitch_h_m": layout["pitch_h_mm"] / 1000.0,
        "pitch_v_m": layout["pitch_v_mm"] / 1000.0,
        "board_w_m": layout["board_w_mm"] / 1000.0,
        "board_h_m": layout["board_h_mm"] / 1000.0,
        "layout": "10 11 / 12 13, row-major, row 0 on the orientation-marker side",
        "grid_frame": ("grid_pose.py frame G: origin at tag 10's center. MEASURED on the "
                       "real printed board 2026-10-05 (three cameras agreeing to ~1mm): "
                       "+X points LEFT across the sheet and +Y points DOWN it, so tag 11 "
                       "sits at negative X and tag 12 at positive Y. Mirrors "
                       "grid_pose.BOARD_X_HAT / BOARD_Y_HAT."),
        "grid_frame_x_hat": list(GRID_X_HAT),
        "grid_frame_y_hat": list(GRID_Y_HAT),
        "tag_centers_grid_frame_m": layout["tag_centers_grid_frame_m"],
        "orientation_marker": layout["orientation_marker"],
        "measured_after_printing": measured,
    }


def render_tag_image(tag_id, dictionary=DEFAULT_DICT, side_px=720):
    """The tag's own canonical bitmap, straight from cv2's generator (1-bit black border
    included, no white padding -- the sheet's gaps/margins supply the quiet zone)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    return cv2.aruco.generateImageMarker(aruco_dict, int(tag_id), int(side_px))


def render_board(layout, out_prefix, dictionary=DEFAULT_DICT, margin_mm=DEFAULT_MARGIN_MM):
    tag_mm = layout["tag_mm"]
    board_w, board_h = layout["board_w_mm"], layout["board_h_mm"]
    page_w = board_w + 2 * margin_mm
    page_h = board_h + 2 * margin_mm + CAPTION_H_MM

    mm_to_in = 1.0 / 25.4
    fig = plt.figure(figsize=(page_w * mm_to_in, page_h * mm_to_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # Board-local (0,0) -> page coordinates.
    bx, by = margin_mm, margin_mm + CAPTION_H_MM

    for tag_id in layout["tag_ids"]:
        t = layout["tags"][tag_id]
        img = render_tag_image(tag_id, dictionary=dictionary)
        x0, y0 = bx + t["x0_mm"], by + t["y0_mm"]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                  extent=[x0, x0 + tag_mm, y0, y0 + tag_mm], zorder=2)
        # ID label in the wide vertical gap, pushed well clear of the quiet zone:
        # below the top row, above the bottom row.
        if t["row"] == 0:
            ly, va = y0 - 13.0, "top"
        else:
            ly, va = y0 + tag_mm + 13.0, "bottom"
        ax.text(bx + t["cx_mm"], ly, f"ID {tag_id}", ha="center", va=va,
                fontsize=13, fontweight="bold", zorder=3)

    # Orientation marker: solid right-triangle in tag 10's corner + a thick strip along
    # the 10->11 edge. Both live in the margin, outside every tag's quiet zone.
    m = layout["orientation_marker"]
    mx, my, ms = bx + m["x_mm"], by + m["y_mm"], m["size_mm"]
    ax.add_patch(Polygon([[mx, my], [mx + ms, my], [mx, my + ms]],
                         closed=True, facecolor="black", edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((bx, by + board_h + 2.0), board_w, BORDER_STRIP_MM,
                           facecolor="black", edgecolor="none", zorder=3))

    # Print-scale reference line, with end ticks, in the bottom margin.
    ref_y = margin_mm / 2.0 + 2.0
    ax.plot([bx, bx + REF_LINE_MM], [ref_y, ref_y], color="black", linewidth=1.5)
    for x in (bx, bx + REF_LINE_MM):
        ax.plot([x, x], [ref_y - 1.5, ref_y + 1.5], color="black", linewidth=1.5)
    ax.text(bx + REF_LINE_MM + 4, ref_y,
            f"{REF_LINE_MM:.0f} mm reference -- measure with a ruler after printing",
            va="center", ha="left", fontsize=7)

    caption = (
        f"{dictionary}  tags {layout['tag_ids']}  |  {tag_mm:.0f} mm tags, "
        f"pitch {layout['pitch_h_mm']:.0f} mm (short) x {layout['pitch_v_mm']:.0f} mm (long)\n"
        f"Black triangle marks tag {layout['tag_ids'][0]}; the strip runs along the "
        f"{m['border_strip_edge']} edge. Layout is "
        f"{layout['tag_ids'][0]} {layout['tag_ids'][1]} / "
        f"{layout['tag_ids'][2]} {layout['tag_ids'][3]}.\n"
        "PRINT AT 100% SCALE / 'ACTUAL SIZE' -- do NOT use 'Fit to page'. "
        "Mount flat; a curled sheet breaks the planarity assumption.")
    ax.text(page_w / 2.0, margin_mm + CAPTION_H_MM / 2.0 + 2.0, caption,
            va="center", ha="center", fontsize=7.5, linespacing=1.6)

    pdf_path, png_path = f"{out_prefix}.pdf", f"{out_prefix}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path, page_w, page_h


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a printable 4-tag AprilTag board for world registration.")
    parser.add_argument("--tag-mm", default=64.0, type=float,
                        help="Physical black-square edge length of one tag, mm "
                             "(must match board_pose.BOARD_TAG_SIZE_M).")
    parser.add_argument("--gap-h-mm", default=20.0, type=float,
                        help="Edge-to-edge white gap between the two columns, mm.")
    parser.add_argument("--gap-v-mm", default=60.0, type=float,
                        help="Edge-to-edge white gap between the two rows, mm. Must "
                             "differ clearly from --gap-h-mm.")
    parser.add_argument("--tag-ids", nargs=4, type=int, default=list(DEFAULT_TAG_IDS),
                        help="Tag ids in layout order: top-left, top-right, "
                             "bottom-left, bottom-right.")
    parser.add_argument("--dict", dest="dictionary", default=DEFAULT_DICT, type=str,
                        help="cv2.aruco predefined dictionary name.")
    parser.add_argument("--margin-mm", default=DEFAULT_MARGIN_MM, type=float,
                        help="White quiet-zone margin around the board, mm.")
    parser.add_argument("--measured-tag-mm", default=None, type=float,
                        help="Caliper-measured tag edge AFTER printing. Fills the "
                             "metadata's measured_after_printing block.")
    parser.add_argument("--out-prefix",
                        default="../data/apriltag_board_4tag_64mm_uiuc", type=str,
                        help="Output path prefix; writes <prefix>.{pdf,png,json}.")
    return parser.parse_args()


def main():
    args = parse_args()
    layout = tag_layout(tag_mm=args.tag_mm, gap_h_mm=args.gap_h_mm,
                        gap_v_mm=args.gap_v_mm, tag_ids=args.tag_ids)
    pdf_path, png_path, page_w, page_h = render_board(
        layout, args.out_prefix, dictionary=args.dictionary, margin_mm=args.margin_mm)

    meta = board_metadata(tag_mm=args.tag_mm, gap_h_mm=args.gap_h_mm,
                          gap_v_mm=args.gap_v_mm, tag_ids=args.tag_ids,
                          dictionary=args.dictionary,
                          measured_tag_mm=args.measured_tag_mm)
    json_path = f"{args.out_prefix}.json"
    with open(json_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(f"Wrote {json_path}")
    print(f"Board {layout['board_w_mm']:.0f} x {layout['board_h_mm']:.0f} mm, "
          f"page {page_w:.0f} x {page_h:.0f} mm "
          f"({'fits' if page_w <= 210 and page_h <= 297 else 'DOES NOT FIT'} A4 portrait).")
    print(f"Pitch: {layout['pitch_h_mm']:.0f} mm horizontal, "
          f"{layout['pitch_v_mm']:.0f} mm vertical "
          f"(ratio {layout['pitch_v_mm'] / layout['pitch_h_mm']:.2f} -- clearly non-square).")
    print("Next: print at 100% scale, caliper the 50 mm reference line and one tag edge, "
          "then re-run with --measured-tag-mm to record the real geometry.")


if __name__ == "__main__":
    main()
