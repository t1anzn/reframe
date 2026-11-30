"""Loading photos the same way everywhere, so every script sees the same pixels."""

import numpy as np
from PIL import Image, ImageOps


def load_image(path, max_size=1024):
    """Load a photo as an RGB uint8 array of shape (h, w, 3).

    Fixes phone-photo rotation (EXIF) and shrinks it so the longest side is at most max_size,
    keeping the aspect ratio. Small photos are left as they are.
    """
    image = Image.open(path)
    image = ImageOps.exif_transpose(image).convert("RGB") # correct orientation, always 3 channels
    image.thumbnail((max_size, max_size)) # only ever shrinks
    return np.array(image)
