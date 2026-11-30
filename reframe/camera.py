"""Camera maths: pixels to 3D points, moving the camera, and 3D points back to pixels.

Coordinates: x = right, y = down, z = forward (distance from the camera).
Pixel (col, row) has its centre at exactly (col, row); the image centre is (w / 2, h / 2).
"""

import numpy as np


def focal_from_fov(width, fov_deg):
    """Focal length in pixels from a horizontal field of view in degrees.

    fov = 2 * arctan(w / (2 * f))  solved for f  ->  f = (w / 2) / tan(fov / 2)
    """
    return (width / 2) / np.tan(np.radians(fov_deg) / 2)


def backproject(depth, f):
    """Turn every pixel into a 3D point using its distance and the focal length.

    depth: (h, w) distance of each pixel from the camera.
    Returns x, y, z, each (h, w).
    """
    h, w = depth.shape
    col, row = np.meshgrid(np.arange(w), np.arange(h)) # pixel coordinates
    x = (col - w / 2) * depth / f # left-right position in 3D space
    y = (row - h / 2) * depth / f # up-down position in 3D space
    z = depth # distance from the camera
    return x, y, z


def project(x, y, z, f, w, h, near=0.01):
    """Project 3D points onto the image: the reverse of backproject.

    Returns col, row (where each point lands, as decimals) and in_front (True where the point
    is in front of the camera; points at or behind it can't be seen and must be dropped).
    """
    in_front = z > near
    z_safe = np.where(in_front, z, 1.0) # avoid dividing by zero for points that get dropped anyway
    col = f * x / z_safe + w / 2
    row = f * y / z_safe + h / 2
    return col, row, in_front


def guess_pivot(depth):
    """Guess the subject's distance: the median distance in the middle third of the image."""
    h, w = depth.shape
    centre = depth[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
    return np.median(centre)


def orbit(x, y, z, angle_deg, pivot_z):
    """Move the camera around a pivot point straight ahead of it, turning to keep facing it.

    angle_deg > 0 moves the camera to the right around the subject.
    Orbiting the camera is the same as spinning the whole scene the other way around the pivot.
    The spin is around the vertical (up-down) axis, so y stays the same and only x and z change.
    Returns the points' new x, y, z as seen from the moved camera.
    """
    a = np.radians(angle_deg)
    rel_z = z - pivot_z # distance of each point in front of (-) or behind (+) the pivot
    x_new = np.cos(a) * x + np.sin(a) * rel_z
    y_new = y
    z_new = pivot_z - np.sin(a) * x + np.cos(a) * rel_z # distance from the NEW camera
    return x_new, y_new, z_new
