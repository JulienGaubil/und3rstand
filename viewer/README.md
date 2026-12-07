# Probe Viewers

We provide two interactive web viewers:

- `viewer/pointmap_viewer.py`: layer-wise pointmap probe viewer. It shows the probed pointmaps at every layer and the backbone’s final reconstruction. If ground truth is provided, it also shows GT pointmaps, cameras, and per-layer error curves.
- `viewer/attention_viewer.py`: attention viewer. It shows the attention map for a selected query token at every cross-view attention layer and head.

## 1. Pointmap Probe Viewer (`viewer/pointmap_viewer.py`)

### Command line

```bash
python -m viewer.pointmap_viewer --checkpoint jgaubil/und-dust3r --image1 assets/samples/example_view1.jpg --image2 assets/samples/example_view2.jpg
```

Then open `http://127.0.0.1:8000`. Other options: `--device` (default `cpu`), `--host`,
`--port` (default `8000`) and `--resolution` (default `512`).

### Python API

```python
from viewer import ProbeViewerAPI

api = ProbeViewerAPI.from_checkpoint("jgaubil/und-dust3r", device="cuda")
# or, with a loaded backbone and probes: api = ProbeViewerAPI(model, probes, device="cuda")

# Image pairs: a list of paths or a (B, 3, H, W) float tensor per view.
api.show_images(["view1.png"], ["view2.png"], port=8000, resolution=512)

# Stereo batch (view1, view2), with GT when the views contain `pts3d` and `camera_pose`.
api.show_batch((view1, view2), batch_index=0, port=8000)

# In a notebook, embedded as an iframe (inline=True) or in a browser tab.
handle = api.show_images_notebook(["view1.png"], ["view2.png"], resolution=512)  # or show_batch_notebook
handle.stop()
```

---

## 2. Attention Viewer (`viewer/attention_viewer.py`)

### Command line

```bash
python -m viewer.attention_viewer --checkpoint jgaubil/und-dust3r --image1 assets/samples/example_view1.jpg --image2 assets/samples/example_view2.jpg
```

Then open `http://127.0.0.1:8010`. Other options: `--device` (default `cpu`), `--host`,
`--port` (default `8010`) and `--resolution` (default `512`).

### Python API

```python
from viewer import AttentionViewerAPI

api = AttentionViewerAPI.from_checkpoint("jgaubil/und-dust3r", device="cuda")
# or, with a loaded backbone: api = AttentionViewerAPI(model, device="cuda")

# Image pairs: a list of paths or a (B, 3, H, W) float tensor per view.
api.show_images(["view1.png"], ["view2.png"], port=8010, resolution=512)

# Stereo batch (view1, view2).
api.show_batch((view1, view2), batch_index=0, port=8010)

# In a notebook, embedded as an iframe (inline=True) or in a browser tab.
handle = api.show_images_notebook(["view1.png"], ["view2.png"], resolution=512)  # or show_batch_notebook
handle.stop()
```

---

## Input formats (both Python APIs)

- `show_images(images_view1, images_view2)`: each argument is a list of image paths or a `(B,3,H,W)` tensor. Only paths are resized and center-cropped to `resolution`.
- `show_batch(batch)`: accepts `(view1, view2)` or `{"view1": ..., "view2": ...}`. Each view is a dict containing an `img` tensor of shape `(B,3,H,W)`.

Tensors use `[-1,1]` or `[0,255]` values. Both views contain B images, paired by index. Notebook methods accept the same inputs.
