## Setup

Requires Python 3 (developed on 3.15). Run all commands from the repo root.

PyTorch is installed separately because the right build depends on your machine. Everything else is shared in `requirements.txt`.

### Windows

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\Activate.ps1

# 2. Install PyTorch
#    With an NVIDIA GPU (CUDA build):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
#    Without an NVIDIA GPU (CPU only):
pip install torch torchvision

# 3. Install the shared requirements
pip install -r requirements.txt

# 4. Install the shared reframe code so the scripts can import it
pip install -e .
```

The CUDA build needs an up-to-date NVIDIA driver. If `cu132` doesn't work for your GPU, get the right command from the selector at https://pytorch.org/get-started/locally/.

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `venv\Scripts\activate.bat` from Command Prompt.

### Mac

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install PyTorch (includes Apple GPU / MPS support on Apple Silicon)
pip install torch torchvision

# 3. Install the shared requirements
pip install -r requirements.txt

# 4. Install the shared reframe code so the scripts can import it
pip install -e .
```

### Check it worked

```
python scripts/check_device.py
```

On Windows with an NVIDIA GPU this should print `cuda available: True`.

## Usage

### 1. Add your photos

The `data/` folder isn't in the repo, so create it yourself and put your images in it:

```
data/
  photos/
    room_01.png
    ...
```

Supported formats are `.jpg`, `.jpeg` and `.png`.

### 2. Estimate depth

```
python scripts/01_depth.py
```

This runs every photo in `data/photos/` through Depth Anything V2 (Small). For each one it saves `outputs/depth/<name>_depth.png` (a viewable depth map) and `outputs/depth/<name>_depth.npy` (the raw values used by the next step). The model downloads automatically the first time.

### 3. Warp to a new viewpoint

```
python scripts/02_warp.py
```

This orbits the camera around the subject using the depth map, then shows the original image, the orbited view, the holes left behind (raw and cleaned up) and the holes filled with OpenCV's inpainting. The settings are at the top of the script: `name` picks the photo (it must be a `.png` that you've already run step 2 on), and `orbit_deg` sets how far to orbit (negative = left). Small angles, around ±10°, look best.

## Code layout

- `reframe/` holds the shared code: functions only, imported by the scripts.
  - `images.py`: load photos
  - `depth.py`: load depth maps and turn them into distances
  - `camera.py`: pixels to 3D points, orbiting, 3D points back to pixels
  - `render.py`: draw moved points with a z-buffer, clean up hole masks
- `scripts/` holds the steps you run, in order.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the overall plan.
