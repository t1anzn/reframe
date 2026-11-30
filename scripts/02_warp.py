import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import cv2 

# Test image name   
name = "person_02"

# Load the image and preprocess it
image = Image.open(f"./data/photos/{name}.png")
image = ImageOps.exif_transpose(image).convert("RGB")
image.thumbnail((1024, 1024)) # Resize the image
image = np.array(image) # Convert to a NumPy array

# Load the depth map from the .npy file
raw_depth = np.load(f"./outputs/{name}_depth.npy")
#print("depth shape:", raw_depth.shape)

# Make the depth map the same size as the image
h, w = image.shape[:2] # [576, 1024, 3] -> [576, 1024]
print("image:", (h, w), "depth:", raw_depth.shape)
if raw_depth.shape != (h, w): 
    raw_depth = cv2.resize(raw_depth, (w, h))

# Subtract the minimum value so the depth map starts at 0
# Scale the depth map to the range [0, 1] for visualization
d = (raw_depth - raw_depth.min()) / (raw_depth.max() - raw_depth.min())

# Invert the depth map to get a distance map
# d is 1 for the nearest pixel and 0 for the farthest. Flip it into a distance: near becomes small and far becomes large
depth = 1.0 / (d + 0.1) # Invert the depth map and add a small value to avoid division by zero
print("depth range:", depth.min(), depth.max()) # 1-10

#------
# Convert points to 3D points
fov_deg = 60 # Guessing the field of view in degrees 

# Original: fov = 2 * arctan(w / (2 * f))
# Solved for f: f = (w / 2) / tan(fov / 2)
# Focal length in pixels
f = (w / 2) / np.tan(np.radians(fov_deg) / 2)

# Create a grid of pixel coordinates
col, row = np.meshgrid(np.arange(w), np.arange(h)) 

# Backproject: each pixel becomes a 3D point using its depth and the camera intrinsics (f and the image centre)
point_x = (col - w / 2) * depth / f # left-right position in 3D space
point_y = (row - h / 2) * depth / f # up-down position in 3D space
point_z = depth # distance from the camera

# Identity test: project the 3D points straight back to pixels
col_back = f * point_x / point_z + w / 2
row_back = f * point_y / point_z + h / 2
print("max error:", np.abs(col_back - col).max(), np.abs(row_back - row).max()) # expect near 0

#------
# Orbit: the camera circles around a point in the scene (the pivot) while turning to keep facing it

# Pivot: a point straight ahead of the camera, at the subject's distance
# Use the median depth of the centre of the image as a guess for where the subject is
centre = depth[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
pivot_z = np.median(centre)
print("pivot distance:", pivot_z)

orbit_deg = -10 # how far to orbit; positive = camera moves to the right around the subject
a = np.radians(orbit_deg)

# Orbiting the camera is the same as spinning the whole scene the other way around the pivot.
# Spin around the vertical (up-down) axis, so y stays the same and only x and z change.
rel_z = point_z - pivot_z # distance of each point in front of (-) or behind (+) the pivot
x_new = np.cos(a) * point_x + np.sin(a) * rel_z
y_new = point_y
z_new = pivot_z - np.sin(a) * point_x + np.cos(a) * rel_z # distance from the NEW camera

# Project the moved points back to pixels (same formula as the identity test)
# Rows change now too: points that got nearer spread away from the centre, farther ones squeeze in
in_front = z_new > 0.01 # points at or behind the new camera can't be seen
z_safe = np.where(in_front, z_new, 1.0) # avoid dividing by zero for those points (they're dropped later)
col_new = f * x_new / z_safe + w / 2
row_new = f * y_new / z_safe + h / 2

# Draw each point into the 2x2 block of whole pixels around where it lands
# (floor and ceil for both column and row). Rounding to a single pixel leaves 1-pixel cracks
# where neighbouring points spread apart, and in an orbit they can spread up-down as well as sideways.
col_lo, col_hi = np.floor(col_new), np.ceil(col_new)
row_lo, row_hi = np.floor(row_new), np.ceil(row_new)
col_dst = np.concatenate([col_lo, col_hi, col_lo, col_hi]).astype(int) # 4 copies of every point...
row_dst = np.concatenate([row_lo, row_lo, row_hi, row_hi]).astype(int) # ...one for each corner of the 2x2 block
dist_dst = np.concatenate([z_new] * 4) # all 4 copies are the same point, so same distance (from the NEW camera)
colour_dst = np.concatenate([image] * 4) # and the same colour, shape (4h, w, 3)
front_dst = np.concatenate([in_front] * 4)

# Keep only copies that land inside the image and are in front of the camera
inside = (col_dst >= 0) & (col_dst < w) & (row_dst >= 0) & (row_dst < h) & front_dst

# One entry per point that stays in view
colours = colour_dst[inside] # colour of each point
col_kept = col_dst[inside] # its new column
row_kept = row_dst[inside] # its new row
dist_kept = dist_dst[inside] # its distance from the new camera

# Z-buffer: for every new pixel, remember the smallest distance that landed there
zbuf = np.full((h, w), np.inf) # Initialize the z-buffer with infinity (no points have landed yet)
np.minimum.at(zbuf, (row_kept, col_kept), dist_kept) # For each point, update the z-buffer at its new pixel with the minimum distance (nearest point)

# A point wins if it is the nearest one at its new pixel
win = dist_kept == zbuf[row_kept, col_kept]

shifted = np.zeros_like(image) # starts black
shifted[row_kept[win], col_kept[win]] = colours[win]

hole = np.isinf(zbuf) # pixels where nothing landed

#------
# Clean up the hole mask before inpainting
# Pixels on the blurry depth edges get an in-between depth and land as stray dots inside the holes.
# The inpainter would treat those dots as known pixels and smear their wrong colours around.
hole_u8 = hole.astype(np.uint8) # OpenCV works on uint8 images, not True/False
kernel = np.ones((7, 7), np.uint8)
hole_clean = cv2.morphologyEx(hole_u8, cv2.MORPH_CLOSE, kernel) # closing: grow holes then shrink them back, swallowing small specks inside
hole_clean = cv2.dilate(hole_clean, np.ones((3, 3), np.uint8), iterations=2) # grow holes a few pixels past their unreliable edges
hole_clean = hole_clean.astype(bool)
print("hole fraction:", hole.mean(), "-> cleaned:", hole_clean.mean())

#------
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