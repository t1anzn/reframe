"""Preview an orbit of one photo: warp it, show the holes, clean them up and fill them with cv2.inpaint.

Run 01_depth.py first so outputs/depth/<name>_depth.npy exists.
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2

from reframe.images import load_image
from reframe.depth import load_depth, to_distance
from reframe.camera import focal_from_fov, backproject, project, guess_pivot, orbit
from reframe.render import splat, clean_mask

# Settings
name = "person_02" # test image (data/photos/<name>.png)
fov_deg = 60 # guessed horizontal field of view in degrees
orbit_deg = -10 # how far to orbit; positive = camera moves to the right around the subject

# Load the photo and its depth, and turn depth into distance from the camera
image = load_image(f"./data/photos/{name}.png")
h, w = image.shape[:2]
depth = to_distance(load_depth(f"./outputs/depth/{name}_depth.npy", h, w))
print("image:", (h, w), "depth range:", depth.min(), depth.max()) # about 0.9 to 10

# Pixels -> 3D points
f = focal_from_fov(w, fov_deg)
x, y, z = backproject(depth, f)

# Identity test: projecting the 3D points straight back should land every point on its own pixel
col_back, row_back, _ = project(x, y, z, f, w, h)
col, row = np.meshgrid(np.arange(w), np.arange(h))
print("max error:", np.abs(col_back - col).max(), np.abs(row_back - row).max()) # expect near 0

# Orbit the camera around the subject, then project the moved points to the new image
pivot_z = guess_pivot(depth)
print("pivot distance:", pivot_z)
x_new, y_new, z_new = orbit(x, y, z, orbit_deg, pivot_z)
col_new, row_new, in_front = project(x_new, y_new, z_new, f, w, h)

# Draw the moved points; the z-buffer keeps the nearest one where several land on a pixel
shifted, new_depth, hole = splat(image, col_new, row_new, z_new, in_front)

# Clean up the hole mask before inpainting (swallow stray specks, grow past messy edges)
hole_clean = clean_mask(hole)
print("hole fraction:", hole.mean(), "-> cleaned:", hole_clean.mean())

# Fill the holes with OpenCV's inpainting (classical, no neural net: a baseline to compare against later)
# It fills each hole pixel from the known pixels around it, working inwards from the hole's edge.
inpaint_radius = 5 # how many pixels around each hole pixel it looks at
filled = cv2.inpaint(shifted, hole_clean.astype(np.uint8), inpaint_radius, cv2.INPAINT_TELEA)

# Plot the original image, the shifted image, the raw hole mask, the cleaned hole mask and the filled result
fig, ax = plt.subplots(1, 5, figsize=(25, 5))
ax[0].imshow(image)
ax[0].set_title("Original")
ax[1].imshow(shifted)
ax[1].set_title(f"Orbit {orbit_deg}°")
ax[2].imshow(hole, cmap="gray")
ax[2].set_title("Hole mask (white = hole)")
ax[3].imshow(hole_clean, cmap="gray")
ax[3].set_title("Cleaned hole mask")
ax[4].imshow(filled)
ax[4].set_title("Filled (cv2.inpaint)")
plt.show()
