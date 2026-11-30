"""Loading depth maps and turning them into distances."""

import numpy as np
import cv2


def load_depth(path, h, w):
    """Load a raw depth map (.npy from 01_depth.py) and resize it to (h, w) if needed."""
    raw_depth = np.load(path)
    if raw_depth.shape != (h, w):
        raw_depth = cv2.resize(raw_depth, (w, h)) # note: OpenCV takes (width, height)
    return raw_depth


def to_distance(raw_depth):
    """Turn the depth model's output into a distance from the camera (near = small, far = large).

    The model gives large values for NEAR things. We scale it to [0, 1] (1 = nearest),
    then flip it with 1 / (d + 0.1), so the result runs from about 0.9 (nearest) to 10 (farthest).
    The + 0.1 avoids dividing by zero for the farthest pixel.
    """
    d = (raw_depth - raw_depth.min()) / (raw_depth.max() - raw_depth.min())
    return 1.0 / (d + 0.1)
