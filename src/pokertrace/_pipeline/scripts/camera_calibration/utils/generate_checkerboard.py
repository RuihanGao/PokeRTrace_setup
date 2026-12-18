"""Generate a print-ready checkerboard pattern PDF/PNG for camera intrinsic calibration.

Matches the (num_row=13, num_col=8) internal-corner convention that
intrinsic_calibration.py already assumes by default (i.e. 14x9 squares).
The physical square size does NOT need to match any previous board --
intrinsic_calibration.py's object points are unitless grid indices, not
scaled by real-world square size.

Usage:
    python3 generate_checkerboard.py --square_mm 18 --out_prefix ../data/checkerboard_pattern_13x8_18mm
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a printable checkerboard pattern.")
    parser.add_argument("--num_row", default=13, type=int, help="Internal corners along one axis (rows).")
    parser.add_argument("--num_col", default=8, type=int, help="Internal corners along the other axis (cols).")
    parser.add_argument("--square_mm", default=18.0, type=float, help="Physical size of one square, in mm.")
    parser.add_argument("--margin_mm", default=10.0, type=float, help="White quiet-zone margin around the board, in mm.")
    parser.add_argument("--out_prefix", default="../data/checkerboard_pattern_13x8_18mm", type=str,
                         help="Output path prefix (without extension); writes <prefix>.pdf and <prefix>.png.")
    return parser.parse_args()


def main():
    args = parse_args()

    n_cols_sq = args.num_row + 1  # squares = internal_corners + 1
    n_rows_sq = args.num_col + 1
    sq = args.square_mm
    margin = args.margin_mm
    caption_h = 15.0
    ref_line_mm = 50.0

    board_w = n_cols_sq * sq
    board_h = n_rows_sq * sq
    page_w = board_w + 2 * margin
    page_h = board_h + 2 * margin + caption_h

    mm_to_in = 1.0 / 25.4
    fig = plt.figure(figsize=(page_w * mm_to_in, page_h * mm_to_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_aspect("equal")
    ax.axis("off")

    board_x0 = margin
    board_y0 = margin + caption_h
    for i in range(n_rows_sq):
        for j in range(n_cols_sq):
            color = "black" if (i + j) % 2 == 0 else "white"
            ax.add_patch(Rectangle(
                (board_x0 + j * sq, board_y0 + i * sq), sq, sq,
                facecolor=color, edgecolor=None, linewidth=0,
            ))

    # Reference line + ruler ticks to verify print scale with a physical ruler.
    ref_x0 = margin
    ref_y = margin / 2.0
    ax.plot([ref_x0, ref_x0 + ref_line_mm], [ref_y, ref_y], color="black", linewidth=1.5)
    for x in (ref_x0, ref_x0 + ref_line_mm):
        ax.plot([x, x], [ref_y - 1.5, ref_y + 1.5], color="black", linewidth=1.5)
    ax.text(ref_x0 + ref_line_mm + 4, ref_y, f"{ref_line_mm:.0f} mm reference -- measure with a ruler after printing",
            va="center", ha="left", fontsize=7)

    caption = (f"Checkerboard: {n_cols_sq}x{n_rows_sq} squares ({args.num_row}x{args.num_col} internal corners), "
               f"{sq:.0f} mm/square. PRINT AT 100% SCALE / 'ACTUAL SIZE' -- do NOT use 'Fit to page'.")
    ax.text(page_w / 2.0, margin + caption_h / 2.0, caption, va="center", ha="center", fontsize=7, wrap=True)

    pdf_path = f"{args.out_prefix}.pdf"
    png_path = f"{args.out_prefix}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(f"Board: {n_cols_sq}x{n_rows_sq} squares = {args.num_row}x{args.num_col} internal corners, "
          f"{sq:.1f} mm/square, board size {board_w:.0f}x{board_h:.0f} mm, page size {page_w:.0f}x{page_h:.0f} mm.")


if __name__ == "__main__":
    main()
