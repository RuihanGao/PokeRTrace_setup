"""Shared tiling helper for the multi-camera preview/pose viewer windows."""
import cv2
import numpy as np


def tile_grid(images, scale=1.0):
    """Arrange exactly 3 same-size BGR images as a 2-top/1-bottom grid (the
    bottom tile centered), optionally downscaled by `scale` first so the
    combined window fits on screen. Returns one combined image.
    """
    if len(images) != 3:
        raise ValueError(f"tile_grid: expected exactly 3 images, got {len(images)}")

    if scale != 1.0:
        images = [cv2.resize(img, None, fx=scale, fy=scale) for img in images]

    top = np.hstack(images[:2])
    bottom = images[2]

    pad_total = top.shape[1] - bottom.shape[1]
    if pad_total > 0:
        left_pad = pad_total // 2
        right_pad = pad_total - left_pad
        bottom = cv2.copyMakeBorder(bottom, 0, 0, left_pad, right_pad,
                                     cv2.BORDER_CONSTANT, value=(0, 0, 0))
    elif pad_total < 0:
        raise ValueError("tile_grid: bottom tile wider than top row, all 3 inputs "
                          "must be the same size")

    return np.vstack([top, bottom])
