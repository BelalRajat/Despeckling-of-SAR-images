# SARDRN SAR Despeckling GUI

A Gradio-based web interface for running **SAR-DRN + SPA + ECA** despeckling on
Sentinel-1 (or any single-band) GeoTIFF files.

---

## 🗂 Project Structure

```
SARDRN-GUI/
│
├── app.py              ← Gradio application entry point
├── infer.py            ← Tiled inference + GeoTIFF I/O pipeline
├── requirements.txt    ← Python dependencies
│
├── models/
│   ├── __init__.py
│   └── sardrn.py       ← Model architecture (SARDRN + SPA + ECA)
│
├── weights/            ← Place your .pth files here
│   ├── stageA_skip_only.pth
│   └── stageB_skip_only.pth
│
├── outputs/            ← Auto-created; inference results written here
│
└── examples/           ← (optional) sample TIFFs for quick testing
```

---

## ⚡ Quick Start

### 1 — Install dependencies

```bash
# GPU (recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# All other dependencies
pip install -r requirements.txt
```

> **Note**: `rasterio` on Windows is best installed via Conda:
> ```bash
> conda install -c conda-forge rasterio
> ```

### 2 — Place model weights

Copy your trained `.pth` checkpoints:

```
weights/
    stageA_skip_only.pth    ← Stage A (skip_only config, SPA+ECA)
    stageB_skip_only.pth    ← Stage B (skip_only config, SPA+ECA)
```

Each `.pth` file must contain `model_state_dict` and ideally `model_config`
(as saved by the training script in `ALLABLATION_ECA.py`).

### 3 — Launch the app

```bash
python app.py
```

Open your browser at **http://127.0.0.1:7860**

---

## 🖥 GUI Workflow

```
Upload TIFF
    │
    ▼
Choose Model:  ○ Stage A   ○ Stage B
    │
    ▼
Set Tile Size [256]  &  Overlap [32]
    │
    ▼
Click ⚡ Run Despeckling
    │
    ▼
Results:
    • Input Preview   | Denoised Preview
    • Side-by-side Comparison PNG
    • ⬇ Download denoised.tif  (GeoTIFF with original CRS/projection)
    • ⬇ Download denoised.png
```

---

## 📐 Large Scene Handling

For Sentinel-1 scenes (up to 10 000 × 10 000 px) the app uses **tiled
inference** with **cosine blend weighting** to avoid seam artefacts:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Tile Size | 256 px  | Spatial size of each inference tile |
| Overlap   | 32 px   | Overlap between adjacent tiles; blended with a cosine ramp |

Increase tile size if you have abundant VRAM; decrease if you get OOM errors.

---

## 📦 Outputs

Each run creates a timestamped sub-directory inside `outputs/`:

```
outputs/
└── 20260604_153012/
    ├── denoised.tif       ← Float32 GeoTIFF with original CRS & transform
    ├── denoised.png       ← Grayscale preview
    └── comparison.png     ← Side-by-side input | output (for papers)
```

The GeoTIFF can be opened directly in **QGIS**, **ArcGIS**, or **ESA SNAP**.

---

## 🏗 Model Configs

| Label | SPA positions active | Attention mode |
|-------|----------------------|---------------|
| Skip-Only Stage A | `after_L1`, `after_L4` | SPA + ECA |
| Skip-Only Stage B | `after_L1`, `after_L4` | SPA + ECA |

Both models use the `skip_only` ablation config (attention at the two skip-connection
source positions — L1 and L4) as described in the ablation study.

---

## 🔗 References

- **SAR-DRN**: Zhang et al., *Remote Sensing* 2018
- **SPA**: Li et al., arXiv:2012.12481
- **ECA**: Wang et al., *CVPR* 2020
