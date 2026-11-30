from pathlib import Path
import torch
import numpy as np
from PIL import Image
from transformers import pipeline

from reframe.images import load_image

# Pick the best available device: NVIDIA GPU, Apple GPU (MPS) or CPU
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("using", device)

# Load the depth estimation model using the Hugging Face pipeline
depth_model = pipeline(
    "depth-estimation",
    model="depth-anything/Depth-Anything-V2-Small-hf",
    device=device,
)
# Create the output directory if it doesn't exist
out_dir = Path("outputs/depth")
out_dir.mkdir(parents=True, exist_ok=True)

# Possible image file extensions to process
extensions = {".jpg", ".jpeg", ".png"}

for photo in sorted(Path("data/photos").iterdir()):
    if photo.suffix.lower() not in extensions:
        continue # Skips invalid file extensions

    # Load the photo the same way every script does (fix rotation, RGB, longest side at most 1024)
    image = Image.fromarray(load_image(photo))
    result = depth_model(image) # Depth Anything

    result["depth"].save(out_dir / f"{photo.stem}_depth.png") # Save the depth map as a viewable PNG: "{original_filename}_depth.png"
    np.save(out_dir / f"{photo.stem}_depth.npy", result["predicted_depth"].squeeze().cpu().numpy()) # Save the raw predicted depth for the next steps: "{original_filename}_depth.npy"
    print(f"Depth map saved for {photo.name} as {photo.stem}_depth.png")
