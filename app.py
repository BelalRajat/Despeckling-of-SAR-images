# app.py — SARDRN SAR Despeckling Gradio Application
#
# Run:  python app.py
# Open: http://127.0.0.1:7860

import os
import sys
import time
import warnings
import tempfile
from pathlib import Path

warnings.filterwarnings('ignore')

# ── Ensure project root is on PYTHONPATH ────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import torch

from models.sardrn import load_model
from infer import (
    run_inference_pipeline,
    load_tiff,
    preprocess_amplitude,
    save_preview_png,
)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
WEIGHTS_DIR = ROOT / 'weights'
OUTPUTS_DIR = ROOT / 'outputs'
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

WEIGHT_FILES = {
    "Skip-Only  Stage A  (after_L1 + after_L4)": 'stageA_skip_only.pth',
    "Skip-Only  Stage B  (after_L1 + after_L4)": 'stageB_skip_only.pth',
}

# ─────────────────────────────────────────────────────────────────────────────
# Model loading at startup
# ─────────────────────────────────────────────────────────────────────────────
_MODELS: dict = {}


def _try_load(label: str, filename: str):
    path = WEIGHTS_DIR / filename
    if not path.exists():
        print(f"  ⚠  Weight file not found: {path}  (model will be unavailable)")
        return
    try:
        _MODELS[label] = load_model(str(path), device=DEVICE)
        print(f"  ✓  {label}")
    except Exception as exc:
        print(f"  ✗  Failed to load {label}: {exc}")


print("\n" + "=" * 60)
print("  SARDRN SAR Despeckling  —  Loading models…")
print(f"  Device  : {DEVICE}")
if DEVICE == 'cuda':
    print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM    : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print("=" * 60)

for _label, _fname in WEIGHT_FILES.items():
    _try_load(_label, _fname)

if not _MODELS:
    print("\n  ⚠  No weight files found in ./weights/")
    print("     The app will still launch so you can explore the UI.")
    print("     Place .pth files in the weights/ directory to enable inference.\n")

MODEL_CHOICES = list(_MODELS.keys()) or list(WEIGHT_FILES.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Inference wrapper
# ─────────────────────────────────────────────────────────────────────────────

def run_despeckling(
    tiff_file,
    model_choice:          str,
    tile_size:             int,
    overlap:               int,
    batch_size:            int,
    calibrated_intensity:  bool,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
):
    """
    Gradio inference callback.

    Yields:
        (status_text, noisy_preview_path, denoised_preview_path,
         comparison_path, tiff_download_path, png_download_path)
    """
    # ── Validation ────────────────────────────────────────────────────────
    if tiff_file is None:
        yield ("⚠ Please upload a TIFF file first.",
               None, None, None, None, None)
        return

    if model_choice not in _MODELS:
        yield (f"⚠ Model '{model_choice}' is not loaded. "
               f"Please place the .pth file in the weights/ directory.",
               None, None, None, None, None)
        return

    input_path = tiff_file.name if hasattr(tiff_file, 'name') else str(tiff_file)

    if not Path(input_path).exists():
        yield (f"⚠ Input file not found: {input_path}", None, None, None, None, None)
        return

    tile_size  = int(tile_size)
    overlap    = int(overlap)
    batch_size = max(1, int(batch_size))

    if tile_size < 64:
        yield ("⚠ Tile size must be ≥ 64.", None, None, None, None, None)
        return
    if overlap >= tile_size // 2:
        yield (f"⚠ Overlap ({overlap}) must be < tile_size/2 ({tile_size//2}).",
               None, None, None, None, None)
        return

    model = _MODELS[model_choice]
    model.to(DEVICE)

    # ── Output directory (timestamped) ────────────────────────────────────
    run_id  = time.strftime('%Y%m%d_%H%M%S')
    out_dir = OUTPUTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Read + preprocess for input preview (same pipeline as inference) ──
    yield ("🔄 Reading and preprocessing TIFF…", None, None, None, None, None)
    try:
        image_raw, profile = load_tiff(input_path)
        H, W = image_raw.shape
        image_norm, valid_mask = preprocess_amplitude(
            image_raw,
            calibrated_intensity=bool(calibrated_intensity),
            clip_low=1.0,
            clip_high=99.9,
            nodata_threshold=1.0,
        )
    except Exception as exc:
        yield (f"✗ Failed to read TIFF: {exc}", None, None, None, None, None)
        return

    # Save input preview PNG with gamma display
    input_png = str(out_dir / 'input_preview.png')
    save_preview_png(image_norm, input_png,
                     title='Input (Noisy SAR)', valid_mask=valid_mask)

    yield (
        f"🔄 Running inference — {W}×{H} image, model: {model_choice}…",
        input_png, None, None, None, None,
    )

    # ── Progress tracking ─────────────────────────────────────────────────
    def _cb(done, total):
        frac = done / max(total, 1)
        progress(frac, desc=f"Tile {done}/{total}")

    # ── Run full pipeline ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        results = run_inference_pipeline(
            model=model,
            input_tiff_path=input_path,
            output_dir=str(out_dir),
            tile_size=tile_size,
            overlap=overlap,
            batch_size=batch_size,
            device=DEVICE,
            calibrated_intensity=bool(calibrated_intensity),
            clip_low=1.0,
            clip_high=99.9,
            nodata_threshold=1.0,
            progress_callback=_cb,
        )
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        yield (f"✗ Inference failed:\n{exc}\n\n{tb}",
               input_png, None, None, None, None)
        return

    elapsed = time.perf_counter() - t0
    mins, secs = divmod(int(elapsed), 60)
    time_str = f"{mins}m {secs}s" if mins else f"{secs}s"

    m = results.get('metrics', {})
    status = (
        f"✅ Done in {time_str}  |  {W}×{H}  |  Device: {DEVICE.upper()}\n"
        f"ENL ×{m.get('ENL_ratio','?')}  │  "
        f"EPI {m.get('EPI','?')}  │  "
        f"SSI {m.get('SSI','?')}  │  "
        f"Tile: {tile_size}  Overlap: {overlap}"
    )

    yield (
        status,
        input_png,
        results['png'],
        results['comparison'],
        results['tiff'],
        results['png'],
    )



# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark premium look
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
/* === Google Font === */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-deep:    #0d1117;
    --bg-card:    #161b22;
    --bg-card2:   #1c2230;
    --border:     #30363d;
    --accent:     #4f8ef7;
    --accent2:    #7c5cfc;
    --accent-grd: linear-gradient(135deg, #4f8ef7 0%, #7c5cfc 100%);
    --text:       #e6edf3;
    --text-muted: #8b949e;
    --green:      #3fb950;
    --red:        #f85149;
    --radius:     12px;
    --shadow:     0 4px 24px rgba(0,0,0,0.45);
}

/* === Base === */
body, .gradio-container {
    font-family: 'Inter', system-ui, sans-serif !important;
    background: var(--bg-deep) !important;
    color: var(--text) !important;
}

/* === Header === */
#app-header {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 28px 36px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
}
#app-title {
    font-size: 2rem;
    font-weight: 700;
    background: var(--accent-grd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 6px 0;
}
#app-subtitle {
    font-size: 0.95rem;
    color: var(--text-muted);
    margin: 0;
}

/* === Sections === */
.section-box {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
    transition: border-color 0.2s;
}
.section-box:hover { border-color: var(--accent); }

.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 14px;
}

/* === Upload component === */
.upload-zone .wrap {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--bg-card2) !important;
    transition: border-color 0.25s, background 0.25s;
}
.upload-zone .wrap:hover {
    border-color: var(--accent) !important;
    background: rgba(79,142,247,0.05) !important;
}

/* === Radio buttons === */
.radio-group .wrap { gap: 10px !important; }
.radio-group label {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 10px 16px !important;
    cursor: pointer;
    transition: all 0.2s;
    color: var(--text) !important;
    font-size: 0.88rem !important;
}
.radio-group label:hover {
    border-color: var(--accent) !important;
    background: rgba(79,142,247,0.08) !important;
}
.radio-group label.selected,
.radio-group input[type="radio"]:checked + label {
    border-color: var(--accent) !important;
    background: rgba(79,142,247,0.15) !important;
    color: var(--accent) !important;
}

/* === Sliders / number inputs === */
input[type="number"], .number input {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.92rem !important;
    padding: 8px 12px !important;
}
input[type="number"]:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79,142,247,0.2) !important;
    outline: none !important;
}

/* === Run button === */
#run-btn {
    background: var(--accent-grd) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 14px 32px !important;
    letter-spacing: 0.02em;
    box-shadow: 0 4px 20px rgba(79,142,247,0.35) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    cursor: pointer;
    width: 100%;
}
#run-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(79,142,247,0.5) !important;
}
#run-btn:active { transform: translateY(0) !important; }

/* === Status box === */
#status-box textarea, #status-box .prose {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    padding: 10px 14px !important;
}

/* === Image previews === */
.preview-image img {
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    transition: transform 0.25s, box-shadow 0.25s;
}
.preview-image img:hover {
    transform: scale(1.01);
    box-shadow: 0 8px 32px rgba(0,0,0,0.6) !important;
}

/* === Download buttons === */
.download-btn button, #dl-tiff button, #dl-png button {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-size: 0.9rem !important;
    padding: 10px 18px !important;
    transition: border-color 0.2s, background 0.2s;
    width: 100%;
}
.download-btn button:hover, #dl-tiff button:hover {
    border-color: var(--green) !important;
    color: var(--green) !important;
}
#dl-png button:hover {
    border-color: var(--accent2) !important;
    color: var(--accent2) !important;
}

/* === Metrics row === */
#metrics-bar {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 20px;
    font-size: 0.85rem;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
}

/* === Footer === */
#app-footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.78rem;
    margin-top: 24px;
    padding: 16px;
    border-top: 1px solid var(--border);
}

/* General panel darkening */
.gr-panel, .gr-box, .gradio-row {
    background: transparent !important;
}
.label-wrap { color: var(--text-muted) !important; font-size: 0.82rem !important; }

/* Tabs */
.tab-nav button {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500;
    transition: color 0.2s, border-color 0.2s;
}
.tab-nav button.selected {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(
        title="SARDRN SAR Despeckling",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.blue,
            secondary_hue=gr.themes.colors.purple,
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        ),
    ) as demo:

        # ── Header ───────────────────────────────────────────────────────
        gr.HTML("""
        <div id="app-header">
            <h1 id="app-title">🛰 SARDRN SAR Despeckling</h1>
            <p id="app-subtitle">
                SAR-DRN &plus; Sub-band Pyramid Attention (SPA) &plus;
                Efficient Channel Attention (ECA) &nbsp;|&nbsp;
                Georeferenced GeoTIFF output &nbsp;|&nbsp;
                Tiled inference for large Sentinel-1 scenes
            </p>
        </div>
        """)

        # ── Main layout: left controls | right outputs ────────────────────
        with gr.Row(equal_height=False):

            # ── LEFT PANEL ────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=340):

                # Upload
                gr.HTML('<p class="section-label">📁 Input</p>')
                tiff_input = gr.File(
                    label="Upload Sentinel-1 / SAR GeoTIFF",
                    file_types=['.tif', '.tiff'],
                    elem_classes=['upload-zone'],
                )

                gr.HTML('<p class="section-label" style="margin-top:18px">🧠 Model Selection</p>')
                model_radio = gr.Radio(
                    choices=MODEL_CHOICES,
                    value=MODEL_CHOICES[0],
                    label="",
                    elem_classes=['radio-group'],
                )

                gr.HTML('<p class="section-label" style="margin-top:18px">⚙️ Tiling Parameters</p>')
                with gr.Row():
                    tile_size = gr.Number(
                        label="Tile Size (px)",
                        value=256,
                        precision=0,
                        minimum=64,
                        maximum=2048,
                    )
                    overlap = gr.Number(
                        label="Overlap (px)",
                        value=32,
                        precision=0,
                        minimum=0,
                        maximum=256,
                    )
                with gr.Row():
                    batch_size_inp = gr.Number(
                        label="Batch Size (tiles)",
                        value=2,
                        precision=0,
                        minimum=1,
                        maximum=32,
                    )
                    calibrated_cb = gr.Checkbox(
                        label="Calibrated Intensity (σ⁰)",
                        value=False,
                        info="Check if TIFF stores calibrated intensity (σ⁰); app will take √ to get amplitude.",
                    )

                gr.HTML('<div style="height:8px"></div>')

                # Device info badge
                device_color = "#3fb950" if DEVICE == "cuda" else "#f0883e"
                device_label = (
                    f"🖥 GPU: {torch.cuda.get_device_name(0)}"
                    if DEVICE == "cuda" else "🖥 CPU mode (no CUDA detected)"
                )
                gr.HTML(f"""
                <div id="metrics-bar">
                    <span style="color:{device_color}">●</span>&nbsp;
                    {device_label}
                </div>
                """)

                gr.HTML('<div style="height:12px"></div>')

                run_btn = gr.Button("⚡ Run Despeckling", elem_id="run-btn", variant="primary")

                status_box = gr.Textbox(
                    label="Status",
                    value="Ready — upload a TIFF and click Run.",
                    interactive=False,
                    lines=3,
                    elem_id="status-box",
                )

            # ── RIGHT PANEL ───────────────────────────────────────────────
            with gr.Column(scale=2, min_width=500):

                with gr.Tabs():

                    # ── Tab 1: Previews ────────────────────────────────────
                    with gr.TabItem("🖼 Previews"):
                        gr.HTML('<p class="section-label">Input  →  Output</p>')
                        with gr.Row():
                            noisy_preview = gr.Image(
                                label="Input Preview",
                                type="filepath",
                                elem_classes=['preview-image'],
                            )
                            denoised_preview = gr.Image(
                                label="Denoised Preview",
                                type="filepath",
                                elem_classes=['preview-image'],
                            )

                    # ── Tab 2: Side-by-side ────────────────────────────────
                    with gr.TabItem("↔ Comparison"):
                        gr.HTML('<p class="section-label">Side-by-side — Input | Output</p>')
                        comparison_image = gr.Image(
                            label="Comparison",
                            type="filepath",
                            elem_classes=['preview-image'],
                        )

                # ── Downloads ─────────────────────────────────────────────
                gr.HTML('<p class="section-label" style="margin-top:18px">📥 Downloads</p>')
                with gr.Row():
                    dl_tiff = gr.File(
                        label="⬇ Denoised GeoTIFF (.tif)",
                        elem_id="dl-tiff",
                        interactive=False,
                    )
                    dl_png = gr.File(
                        label="⬇ Denoised PNG",
                        elem_id="dl-png",
                        interactive=False,
                    )

        # ── Footer ────────────────────────────────────────────────────────
        gr.HTML("""
        <div id="app-footer">
            SARDRN SAR Despeckling GUI &nbsp;·&nbsp;
            SAR-DRN (Zhang et al., 2018) + SPA (Li et al., 2020) + ECA (Wang et al., CVPR 2020)
            &nbsp;·&nbsp; Built with Gradio
        </div>
        """)

        # ── Wiring ────────────────────────────────────────────────────────
        run_btn.click(
            fn=run_despeckling,
            inputs=[tiff_input, model_radio, tile_size, overlap,
                    batch_size_inp, calibrated_cb],
            outputs=[
                status_box,
                noisy_preview,
                denoised_preview,
                comparison_image,
                dl_tiff,
                dl_png,
            ],
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )
