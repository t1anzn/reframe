# Reframe: Architecture

Turn a single photo into a scene you can orbit by dragging. The user drags on the image, the view moves in real time, and when they let go any remaining gaps are filled.


## Design

The slow work happens **once, when a photo is uploaded**: estimate depth, cut out the subject, and fill in the background behind the subject with a high-quality (slow) inpainting model. That produces two **layers** (background and subject), each with colour and depth. Orbiting is then just drawing those two layers from a different camera angle, which a browser can do at 60 fps with WebGL. On release, a **small, fast inpainting network that we train ourselves** fills whatever small gaps are left (frame edges, slivers the layers don't cover).

```
UPLOAD (once per photo, ~1–2 min, on a GPU server)
  photo ─┬─ depth model ─────────────────────────────► depth
         ├─ segmentation ────────────────────────────► subject mask (soft edges)
         └─ FLUX.1 Fill (behind subject mask) ───────► clean background
                                └─ depth model ──────► background depth
         ─────────────────────────────────────────────► layers + meta.json

DRAG (every frame, in the browser)
  background mesh + subject mesh ── orbit camera ─────► rendered view (60 fps)

RELEASE (< 1 s)
  rendered view + depth + hole mask ── our network ───► final view
```

## Why this design

Measured on the test photo (`person_02`, 683×1024) on an RTX 3090:

| Approach | Time per image | Quality on the gap beside the subject |
|---|---|---|
| `cv2.inpaint` | instant | Blurry, dark halo from the jacket |
| LaMa | 1.7 s | Real texture, but extends the jacket into the background |
| FLUX.1 Fill (fp8, 40 steps) | ~114 s | Clean: continues railings behind the subject |

- FLUX is the only one that fills that gap correctly, but it is far too slow to run every time the user lets go. So it runs **once on upload**, on the background layer only, and every later frame reuses that result.
- Warping a single depth surface tears badly beyond about 10–15° (tested at 30°). Splitting the scene into a subject layer and a pre-filled background layer means the area behind the subject is already there when it's revealed.
- Neither `cv2.inpaint` nor LaMa knows which side of a hole is near or far, so both bleed the subject into the background. A network that also takes **depth** as input can learn to fill from the background side only. That is what we train (see [Neural network](#neural-network)).

## Components

### 1. Offline pipeline (Python)

Runs on upload. Also runnable from the command line for development.

| Step | Input → output | Model / method | Notes |
|---|---|---|---|
| Depth | photo → depth map | Depth Anything V2 Small (current). Candidate: Depth Pro (metric depth + estimates focal length, so no `fov_deg` guess) | Already in `01_depth.py` |
| Subject mask | photo → soft alpha mask | Segmentation / matting model (TBD, e.g. SAM or a person-matting model) | Soft edges matter for hair |
| Background fill | photo + dilated subject mask → clean background | FLUX.1 Fill [dev], fp8 weights, CPU offload | Prompt describes the background, not the subject |
| Background depth | clean background → depth | Same depth model as above | Must be re-estimated: the area behind the subject has no depth until it's filled |
| Pivot + limits | depth + mask → `meta.json` | Median subject depth | Pivot = what the camera orbits around |

**Layer format** (one folder per photo):

```
layers/<photo_id>/
  bg.png          background RGB, subject removed and filled
  bg_depth.png    16-bit depth for the background
  fg.png          subject RGBA (alpha = soft mask)
  fg_depth.png    16-bit depth for the subject
  meta.json       { width, height, focal_px, pivot_z, max_orbit_deg, depth_scale }
```

Depth is stored as 16-bit PNG rather than `.npy` so the browser can load it as a texture.

### 2. Web viewer (browser)

- **three.js / WebGL.** Each layer is a grid mesh (e.g. 256 × N vertices) whose vertices are pushed back by the depth texture, using the same backprojection as `02_warp.py` (`x = (col - w/2) * z / f`).
- **Drag to orbit.** Horizontal drag rotates the camera around the pivot, using the same orbit as `02_warp.py`. Clamp to `max_orbit_deg`, starting at about ±10–15°.
- **Hiding edges.** Zoom in slightly so the frame edges are never revealed within the allowed angle.
- **Depth-edge cuts.** Discard triangles that span a large depth jump (subject outline, railings) so they don't stretch like a rubber sheet. Done in the shader.
- **Draw order.** Background first, then subject with alpha blending.

### 3. Release fill (our network)

On release:

1. Render the current view plus a depth buffer and hole mask. Holes are pixels that neither layer covers.
2. Clean the hole mask (closing + dilation, as in `02_warp.py`).
3. Run our inpainting network on RGB + depth + mask.
4. Fade the result in over the rendered view.

Target: **under 100 ms**. Run it either in the browser (ONNX Runtime Web with WebGPU; no server round trip) or on the server (simpler, but adds latency).

### 4. Backend (Python, FastAPI)

- `POST /photos`: upload a photo. Starts the offline pipeline and returns an id.
- `GET /photos/{id}/status`: reports progress, since the FLUX step takes minutes.
- `GET /photos/{id}/layers/...`: serves the layer files.
- `POST /fill` (only if the release fill runs on the server): image + depth + mask → filled image.

Needs a GPU with about 24 GB for FLUX (an RTX 3090 works with fp8 weights).

## Neural network

**Task:** depth-aware inpainting of disocclusion holes, meaning areas revealed when the camera moves.

**Training data (self-supervised, no multi-view photos needed):**
1. Take a photo and its depth map.
2. Orbit forward by a random angle with the warp code. This leaves holes.
3. Orbit back to the original view. The hidden areas come back as holes **in the original view**, with realistic disocclusion shapes.
4. Input = original photo with those holes cut out. Target = the original photo.
5. Mix in subject-shaped masks (from segmentations of other photos) so the network also learns to fill in behind a subject.
6. Apply the same mask cleanup as at inference time.

Source photos: a few thousand scene photos (Places365, a COCO subset, or our own). Train on 256×256 crops.

**Model:**
- Input: 5 channels (RGB, depth, mask). Output: RGB for the holes, with optional depth for the holes.
- U-Net with gated convolutions. Small enough to export to ONNX and run in real time.
- Loss: L1 on the hole region + perceptual (VGG) loss. Add an adversarial loss only if results are too blurry.

**Evaluation (on held-out warp-back examples):**
- Metrics: PSNR, SSIM, LPIPS, plus inference time.
- Baselines: `cv2.inpaint` (floor), LaMa (fast pretrained), FLUX.1 Fill (quality ceiling).
- Focus: the band beside the subject, where depth awareness should help most.
- Ablation: the same network **without** the depth channel, to show whether depth is what makes the difference.

## Proposed repo layout

```
reframe/
  ARCHITECTURE.md
  README.md
  requirements.txt
  reframe/              shared Python code (importable)
    images.py           load photos the same way everywhere
    camera.py           backproject, orbit, project
    render.py           point splat / z-buffer render, hole mask + cleanup
    depth.py            depth model wrapper
    segment.py          subject mask
    inpaint.py          cv2 / LaMa / FLUX / our model behind one interface
    layers.py           build + save the layer folder
  scripts/              numbered steps you can run one at a time
    01_depth.py
    02_warp.py          preview an orbit (current experiment)
    03_make_dataset.py
    04_train_inpaint.py
    05_eval.py
    06_build_layers.py
  server/app.py         FastAPI backend
  web/                  three.js viewer
  data/  outputs/  models/  layers/   (gitignored)
```

## Milestones

| # | Milestone | Status |
|---|---|---|
| M0 | Depth estimation, orbit warp, hole mask cleanup, inpainting comparison (cv2 / LaMa / FLUX) | **Done** |
| M1 | Refactor warp code into `reframe/camera.py` + `reframe/render.py` | **Done** |
| M2 | Training data: `03_make_dataset.py` (warp forward → back) | Next |
| M3 | Train + evaluate the inpainting network against the baselines | |
| M4 | Layered pipeline: subject mask, FLUX background fill, background depth, `meta.json` | |
| M5 | Web viewer with static layers: drag to orbit, no backend | |
| M6 | Release fill in the viewer with our network (ONNX) | |
| M7 | Backend: upload → layers, served to the viewer | |

M2–M3 (the network) and M4–M5 (layers + viewer) don't depend on each other and can be done in either order. M1 comes first because both need the warp code as functions.

## Open questions

- **Depth model:** keep Depth Anything V2, or switch to Depth Pro for metric depth and a real focal length?
- **Segmentation:** which model handles hair and fine edges well enough for the subject layer?
- **Max orbit angle:** what looks convincing with two layers? Start at ±10°, then test.
- **Subject self-occlusion:** orbiting reveals sides of the subject that weren't in the photo. Accept small angles, or let the release fill handle it?
- **Release fill location:** browser (ONNX Runtime Web) vs server. Depends on how small the network ends up.
- **Hosting:** FLUX needs a ~24 GB GPU. Fine locally for a demo; a public deployment would need a GPU server.
- **Licences:** FLUX.1 Fill [dev] is non-commercial. That's fine for a course project but would need replacing for anything commercial.
