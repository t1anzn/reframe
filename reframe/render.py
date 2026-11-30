"""Drawing moved points into a new image, and cleaning up the holes left behind."""

import numpy as np
import cv2


def splat(image, col, row, dist, keep):
    """Draw every point into the new image, keeping the nearest one where several land on a pixel.

    image: (h, w, 3) colour of each point (one point per source pixel).
    col, row: (h, w) where each point lands in the new image, as decimals (from camera.project).
    dist: (h, w) each point's distance from the NEW camera (used to decide which point is in front).
    keep: (h, w) True for points that should be drawn (e.g. in front of the camera, not a hole).

    Returns:
      new_image: (h, w, 3), black where nothing landed
      new_depth: (h, w) distance of the visible point at each pixel, inf where nothing landed.
                 This is the new view's depth map (needed to warp the new view again).
      hole:      (h, w) True where nothing landed
    """
    h, w = image.shape[:2]

    # Draw each point into the 2x2 block of whole pixels around where it lands
    # (floor and ceil for both column and row). Rounding to a single pixel leaves 1-pixel cracks
    # where neighbouring points spread apart, and in an orbit they can spread up-down as well as sideways.
    col_lo, col_hi = np.floor(col), np.ceil(col)
    row_lo, row_hi = np.floor(row), np.ceil(row)
    col_dst = np.concatenate([col_lo, col_hi, col_lo, col_hi]).astype(int) # 4 copies of every point...
    row_dst = np.concatenate([row_lo, row_lo, row_hi, row_hi]).astype(int) # ...one for each corner of the 2x2 block
    dist_dst = np.concatenate([dist] * 4) # all 4 copies are the same point, so same distance
    colour_dst = np.concatenate([image] * 4) # and the same colour, shape (4h, w, 3)
    keep_dst = np.concatenate([keep] * 4)

    # Keep only copies that land inside the image and are allowed to be drawn
    inside = (col_dst >= 0) & (col_dst < w) & (row_dst >= 0) & (row_dst < h) & keep_dst

    # One entry per copy that stays in view
    colours = colour_dst[inside]
    col_kept = col_dst[inside]
    row_kept = row_dst[inside]
    dist_kept = dist_dst[inside]

    # Z-buffer: for every new pixel, remember the smallest distance that landed there
    zbuf = np.full((h, w), np.inf) # infinity = nothing has landed yet
    np.minimum.at(zbuf, (row_kept, col_kept), dist_kept)

    # A point wins if it is the nearest one at its new pixel
    win = dist_kept == zbuf[row_kept, col_kept]

    new_image = np.zeros_like(image) # starts black
    new_image[row_kept[win], col_kept[win]] = colours[win]

    hole = np.isinf(zbuf) # pixels where nothing landed
    return new_image, zbuf, hole


def clean_mask(hole, close_size=7, grow=2):
    """Clean up a hole mask before inpainting.

    Pixels on blurry depth edges get an in-between depth and land as stray dots inside the holes.
    An inpainter would treat those dots as known pixels and smear their wrong colours around.

    close_size: closing (grow holes then shrink them back) with this kernel swallows specks up to about this size.
    grow: how many times to dilate by 1 pixel, pushing holes past their unreliable edges.
    """
    hole_u8 = hole.astype(np.uint8) # OpenCV works on uint8 images, not True/False
    kernel = np.ones((close_size, close_size), np.uint8) # kernel for closing
    cleaned = cv2.morphologyEx(hole_u8, cv2.MORPH_CLOSE, kernel) # swallow stray specks
    cleaned = cv2.dilate(cleaned, np.ones((3, 3), np.uint8), iterations=grow) # grow past messy edges
    return cleaned.astype(bool) # back to True/False  
