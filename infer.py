# infer.py
# Full TIFF preprocessing + tiled SARDRN inference pipeline.
#
# Preprocessing pipeline matches denoise_sardrn_tiff_full_enl.py exactly:
#   1. Read GeoTIFF  (rasterio, preserves CRS/transform)
#   2. Build nodata / border-zero mask
#   3. Amplitude → intensity conversion  (optional, for calibrated SLC)
#   4. Percentile clip on VALID pixels only  (default 1st – 99.9th)
#   5. Normalise to [0, 1] on VALID pixels only
#   6. Tiled SARDRN inference with cosine-blend stitching
#   7. Denoise in the normalised domain → save GeoTIFF + PNG previews

import numpy as np
import torch
import rasterio
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gc


# ─────────────────────────────────────────────────────────────────────────────
# GeoTIFF I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_tiff(tiff_path: str):
    """
    Read a single-band GeoTIFF.

    Returns:
        image   : float32 np.ndarray, shape (H, W)  — raw pixel values
        profile : rasterio profile dict (CRS, transform, nodata, dtype, …)
    """
    with rasterio.open(tiff_path) as src:
        image   = src.read(1).astype(np.float32)
        profile = src.profile.copy()
    return image, profile


def save_tiff(output_path: str, image: np.ndarray, profile: dict):
    """
    Save a float32 2-D image as GeoTIFF, preserving the original georeference.

    Args:
        output_path : destination path (.tif / .tiff)
        image       : float32 np.ndarray, shape (H, W)
        profile     : rasterio profile dict from the source TIFF
    """
    p = profile.copy()
    p.update(dtype=rasterio.float32, count=1, compress='lzw', nodata=None)
    with rasterio.open(output_path, 'w', **p) as dst:
        dst.write(image.astype(np.float32), 1)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing  (mirrors preprocess_amplitude from the reference script)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_amplitude(
    raw_image: np.ndarray,
    calibrated_intensity: bool = False,
    clip_low:  float = 1.0,
    clip_high: float = 99.9,
    nodata_threshold: float = 0.0,
):
    """
    Preprocess a raw SAR amplitude (or intensity) image into a float32
    normalised array in [0, 1], exactly as done in the reference pipeline.

    Steps
    -----
    1. Convert to float32, replace NaN / Inf with 0.
    2. If calibrated intensity (σ⁰), convert to amplitude first (sqrt), and
       set nodata_threshold to 1e-4 to keep valid low-backscatter pixels while
       still excluding border/nodata zeros.
    3. Build a *valid mask*: pixels with value > nodata_threshold are valid.
       For raw amplitude, threshold=0 means only exact border zeros are excluded.
       For calibrated intensity (after sqrt), threshold=1e-4 is used.
       This avoids the old 1st-percentile noise-floor approach that incorrectly
       masked valid low-backscatter pixels, causing black dot artifacts.
    4. Clip at (clip_low, clip_high) percentile **of valid pixels only**.
    5. Normalise to [0, 1] **using valid-pixel statistics only**.
    6. Zero-fill invalid pixels so they don't corrupt the network.

    Args:
        raw_image            : float32 2-D array from rasterio
        calibrated_intensity : if True, raw_image is σ⁰ intensity → sqrt taken
        clip_low             : lower percentile for amplitude clipping (default 1.0)
        clip_high            : upper percentile for amplitude clipping (default 99.9)
        nodata_threshold     : absolute threshold; pixels ≤ this are treated as
                               nodata/border zeros.  Default 0.0 (only exact zeros
                               masked).  Auto-forced to 1e-4 when
                               calibrated_intensity=True.

    Returns:
        normalised : float32 (H, W) in [0, 1]; invalid pixels = 0
        valid_mask : bool (H, W) True where pixel is valid / non-border
    """
    image = raw_image.astype(np.float32)

    # --- Replace NaN / Inf ---------------------------------------------------
    image = np.where(np.isfinite(image), image, 0.0)

    # --- Amplitude conversion ------------------------------------------------
    # Do this BEFORE building the valid mask so that threshold comparisons are
    # made in the amplitude domain (matching the reference pipeline).
    if calibrated_intensity:
        # σ⁰ intensity → amplitude (avoid sqrt of negatives)
        image = np.sqrt(np.maximum(image, 0.0))
        # Calibrated σ⁰ amplitude values are small floats (typically 0–1).
        # Use 1e-4 to exclude near-zero nodata while keeping valid low-scatterers.
        nodata_threshold = 1e-4
    # else: nodata_threshold stays 0.0 — only exact border zeros are excluded.

    # Ensure non-negative amplitude
    image = np.maximum(image, 0.0)

    # --- Build valid mask -----------------------------------------------------
    # Pixels strictly above the threshold are valid.  With default threshold=0
    # this excludes only exact zero-valued border pixels (Sentinel-1 GRD nodata).
    # With threshold=1e-4 (calibrated intensity) it also excludes near-zero noise.
    valid_mask = image > nodata_threshold
    if not valid_mask.any():
        # Safety fallback: if threshold is too aggressive for this data, use all
        # pixels (better to process everything than to produce a blank image).
        print("[WARNING] preprocess_amplitude: valid_mask is empty after "
              f"threshold={nodata_threshold:.2e}; falling back to all pixels.")
        valid_mask = np.ones_like(image, dtype=bool)

    # --- Percentile clip on valid pixels only --------------------------------
    valid_pixels = image[valid_mask]
    if valid_pixels.size == 0:
        # Should not reach here due to the fallback above, but keep it safe.
        valid_pixels = image.ravel()
        valid_mask   = np.ones_like(image, dtype=bool)

    p_lo  = float(np.percentile(valid_pixels, clip_low))
    p_hi  = float(np.percentile(valid_pixels, clip_high))

    if p_hi <= p_lo:
        p_hi = p_lo + 1e-6

    image = np.clip(image, p_lo, p_hi)

    # --- Normalise to [0, 1] on valid pixels only ----------------------------
    vmin = p_lo
    vmax = p_hi
    normalised = (image - vmin) / (vmax - vmin + 1e-10)
    normalised = np.clip(normalised, 0.0, 1.0).astype(np.float32)

    # Zero-fill invalid (border / nodata) pixels
    normalised[~valid_mask] = 0.0

    return normalised, valid_mask


# ─────────────────────────────────────────────────────────────────────────────
# Cosine blend weight window
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_window_1d(size: int, overlap: int) -> np.ndarray:
    w = np.ones(size, dtype=np.float32)
    if overlap > 0 and size > 2 * overlap:
        ramp = np.hanning(2 * overlap).astype(np.float32)
        w[:overlap]  = ramp[:overlap]
        w[-overlap:] = ramp[overlap:]
    return w


def _make_weight_map(h: int, w: int, overlap: int) -> np.ndarray:
    """2-D cosine blend weight map.

    The first element of np.hanning is exactly 0, so without clipping the
    outer-edge pixels of each tile would accumulate zero weight, leading to
    division-by-zero and black border artifacts.  Clipping to 1e-6 prevents
    this (matches the reference pipeline's np.clip(..., 1e-6, None)).
    """
    wy = _cosine_window_1d(h, overlap)[:, None]
    wx = _cosine_window_1d(w, overlap)[None, :]
    return np.clip(wy * wx, 1e-6, None)


# ─────────────────────────────────────────────────────────────────────────────
# Core tiled inference  (mirrors tiled_denoise from the reference script)
# ─────────────────────────────────────────────────────────────────────────────

def tiled_denoise(
    model,
    image_norm: np.ndarray,
    tile_size:  int = 256,
    overlap:    int = 32,
    batch_size: int = 1,
    device:     str = 'cpu',
    progress_callback=None,
) -> np.ndarray:
    """
    Run SARDRN tiled inference on a pre-normalised [0, 1] float32 2-D image.

    Args:
        model             : SARDRN model in eval mode
        image_norm        : float32 (H, W) in [0, 1]
        tile_size         : spatial size of each tile in pixels
        overlap           : overlap between adjacent tiles (blended with cosine)
        batch_size        : number of tiles to process in one GPU batch
        device            : 'cuda' or 'cpu'
        progress_callback : optional callable(done_tiles, total_tiles)

    Returns:
        denoised_norm     : float32 (H, W) in [0, 1]
    """
    H, W = image_norm.shape
    step = tile_size - overlap

    # Collect tile positions
    def _positions(length):
        pts = list(range(0, length - tile_size + 1, step))
        if not pts or pts[-1] + tile_size < length:
            pts.append(max(0, length - tile_size))
        return pts

    ys = _positions(H)
    xs = _positions(W)

    total_tiles = len(ys) * len(xs)
    done_tiles  = 0

    # Accumulation buffers (float64 for numerical precision)
    output = np.zeros((H, W), dtype=np.float64)
    weight = np.zeros((H, W), dtype=np.float64)
    wmap   = _make_weight_map(tile_size, tile_size, overlap).astype(np.float64)

    model.eval()

    # Collect tile batches
    batch_tiles   = []  # list of (y, x, tile_np)
    batch_ymins   = []

    def _flush_batch(batch):
        """Process one batch of tiles."""
        nonlocal done_tiles
        if not batch:
            return
        # Stack to (B, 1, tile_size, tile_size)
        tensors = []
        pads    = []
        for y, x, tile in batch:
            th, tw = tile.shape
            pad_h = tile_size - th
            pad_w = tile_size - tw
            if pad_h > 0 or pad_w > 0:
                tile = np.pad(tile, ((0, pad_h), (0, pad_w)), mode='reflect')
            pads.append((th, tw))
            tensors.append(torch.from_numpy(tile).float())

        t_in = torch.stack(tensors, dim=0).unsqueeze(1).to(device)  # (B,1,H,W)
        with torch.no_grad():
            noise_pred = model(t_in)
            t_out = torch.clamp(t_in - noise_pred, 0.0, 1.0)
        tiles_out = t_out.squeeze(1).cpu().numpy()  # (B, tile_size, tile_size)

        for i, (y, x, _) in enumerate(batch):
            th, tw = pads[i]
            tile_out = tiles_out[i, :th, :tw]
            w_crop   = wmap[:th, :tw]
            output[y:y+th, x:x+tw] += tile_out * w_crop
            weight[y:y+th, x:x+tw] += w_crop

            done_tiles += 1
            if progress_callback:
                progress_callback(done_tiles, total_tiles)

    current_batch = []
    for y in ys:
        for x in xs:
            tile = image_norm[y:y+tile_size, x:x+tile_size]
            current_batch.append((y, x, tile))
            if len(current_batch) >= batch_size:
                _flush_batch(current_batch)
                current_batch = []
                gc.collect()
                if device == 'cuda' or (hasattr(device, 'type') and
                                         str(device) == 'cuda'):
                    torch.cuda.empty_cache()

    if current_batch:
        _flush_batch(current_batch)

    weight = np.maximum(weight, 1e-10)
    return np.clip((output / weight).astype(np.float32), 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# PNG Preview generators
# ─────────────────────────────────────────────────────────────────────────────

def _sar_display(img_norm: np.ndarray, valid_mask: np.ndarray | None = None):
    """
    Prepare a SAR image for display.

    Applies a mild gamma lift (γ = 0.5) to make dim areas visible, then
    clips at 1.0.  Invalid / border pixels are kept at 0.
    """
    disp = np.sqrt(np.clip(img_norm, 0.0, 1.0))   # gamma 0.5
    if valid_mask is not None:
        disp = disp * valid_mask.astype(np.float32)
    return disp


def save_preview_png(
    image_norm:  np.ndarray,
    output_path: str,
    title:       str = '',
    valid_mask:  np.ndarray | None = None,
):
    """Save a normalised SAR image as a grayscale PNG with gamma display."""
    disp = _sar_display(image_norm, valid_mask)
    plt.figure(figsize=(8, 8))
    plt.imshow(disp, cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
    if title:
        plt.title(title, fontsize=13, pad=8)
    plt.axis('off')
    plt.tight_layout(pad=0.3)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close('all')


def save_comparison_png(
    noisy_norm:    np.ndarray,
    denoised_norm: np.ndarray,
    output_path:   str,
    metrics:       dict | None = None,
    valid_mask:    np.ndarray | None = None,
):
    """
    4-panel comparison figure:
        Input | Denoised | Residual | ENL map
    Matches the style of save_comparison_png from the reference script.
    """
    def _resize_for_display(img, max_px=1200):
        H, W = img.shape
        if max(H, W) <= max_px:
            return img
        scale = max_px / max(H, W)
        from PIL import Image as PILImage
        pil = PILImage.fromarray(
            (np.clip(img, 0, 1) * 255).astype(np.uint8))
        pil = pil.resize((int(W * scale), int(H * scale)), PILImage.LANCZOS)
        return np.array(pil).astype(np.float32) / 255.0

    n_disp = _resize_for_display(_sar_display(noisy_norm,    valid_mask))
    d_disp = _resize_for_display(_sar_display(denoised_norm, valid_mask))
    resid  = _resize_for_display(np.abs(noisy_norm - denoised_norm))

    # ENL local map (8×8 patch variance-based)
    patch = 16
    H, W  = denoised_norm.shape
    enl_map = np.zeros_like(denoised_norm)
    for r in range(0, H - patch + 1, patch):
        for c in range(0, W - patch + 1, patch):
            p = denoised_norm[r:r+patch, c:c+patch]
            mu  = float(p.mean())
            var = float(p.var())
            enl_map[r:r+patch, c:c+patch] = mu * mu / max(var, 1e-10)
    enl_disp = _resize_for_display(np.clip(enl_map / (enl_map.max() + 1e-10), 0, 1))

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    panels = [
        (n_disp,   'gray',      'Input (Noisy SAR)'),
        (d_disp,   'gray',      'SARDRN Denoised'),
        (resid,    'hot',       'Residual |N − D|'),
        (enl_disp, 'viridis',   'ENL Map (Denoised)'),
    ]
    for ax, (img, cmap, ttl) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation='lanczos')
        ax.set_title(ttl, fontsize=12, fontweight='bold', pad=8)
        ax.axis('off')

    # Metrics banner below
    if metrics:
        banner = (
            f"ENL ×{metrics.get('ENL_ratio', '—'):.2f}  │  "
            f"EPI {metrics.get('EPI', '—'):.4f}  │  "
            f"SSI {metrics.get('SSI', '—'):.4f}  │  "
            f"Noisy mean {metrics.get('Noisy_mean', '—'):.4f}  │  "
            f"Denoised mean {metrics.get('Denoised_mean', '—'):.4f}"
        )
        fig.text(0.5, 0.01, banner, ha='center', fontsize=10,
                 color='#cccccc',
                 bbox=dict(boxstyle='round', fc='#1a1a2e', ec='#444'))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close('all')


# ─────────────────────────────────────────────────────────────────────────────
# High-level pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_inference_pipeline(
    model,
    input_tiff_path:     str,
    output_dir:          str,
    tile_size:           int   = 256,
    overlap:             int   = 32,
    batch_size:          int   = 1,
    device:              str   = 'cpu',
    calibrated_intensity: bool = False,
    clip_low:            float = 1.0,
    clip_high:           float = 99.9,
    nodata_threshold:    float = 0.0,
    progress_callback           = None,
):
    """
    Full end-to-end pipeline mirroring denoise_sardrn_tiff_full_enl.py.

        1. Read GeoTIFF
        2. preprocess_amplitude  (mask → clip → normalise on valid pixels)
        3. tiled_denoise
        4. Save: denoised.tif (GeoTIFF), denoised.png, comparison.png

    Returns:
        dict with keys: 'tiff', 'png', 'comparison', 'metrics'
    """
    import time
    from scipy import signal as scipy_signal

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Read ──────────────────────────────────────────────────────────────
    print(f"[1/4] Reading TIFF: {input_tiff_path}")
    image_raw, profile = load_tiff(input_tiff_path)
    H, W = image_raw.shape
    print(f"      Size: {W} × {H}  |  dtype: {image_raw.dtype}")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("[2/4] Preprocessing (nodata mask → percentile clip → normalise)…")
    image_norm, valid_mask = preprocess_amplitude(
        image_raw,
        calibrated_intensity=calibrated_intensity,
        clip_low=clip_low,
        clip_high=clip_high,
        nodata_threshold=nodata_threshold,
    )
    valid_px = int(valid_mask.sum())
    print(f"      Valid pixels: {valid_px:,} / {H*W:,}  "
          f"({100*valid_px/(H*W):.1f}%)")
    print(f"      Normalised range: "
          f"[{float(image_norm[valid_mask].min()):.4f}, "
          f"{float(image_norm[valid_mask].max()):.4f}]")

    # ── 3. Inference ──────────────────────────────────────────────────────────
    print(f"[3/4] Tiled inference  (tile={tile_size}, overlap={overlap}, "
          f"batch={batch_size})…")
    t0 = time.perf_counter()
    denoised_norm = tiled_denoise(
        model,
        image_norm,
        tile_size=tile_size,
        overlap=overlap,
        batch_size=batch_size,
        device=device,
        progress_callback=progress_callback,
    )
    elapsed = time.perf_counter() - t0
    print(f"      Done in {elapsed:.1f}s")

    # Mask border pixels in output too
    denoised_norm[~valid_mask] = 0.0

    # ── 4. Metrics ────────────────────────────────────────────────────────────
    def _enl(img):
        px = img[valid_mask].ravel() if valid_mask is not None else img.ravel()
        px = px[np.isfinite(px)]
        if px.size < 10:
            return 0.0
        mu  = float(px.mean())
        var = float(px.var())
        return float(mu * mu / max(var, 1e-10))

    def _epi(n, d):
        gyn, gxn = np.gradient(n)
        gyd, gxd = np.gradient(d)
        gn = np.sqrt(gxn**2 + gyn**2)
        gd = np.sqrt(gxd**2 + gyd**2)
        num = np.sum(gn * gd)
        den = np.sqrt(np.sum(gn**2) * np.sum(gd**2)) + 1e-10
        return float(num / den)

    def _ssi(n, d):
        try:
            k  = np.ones((7, 7)) / 49.0
            mn = scipy_signal.convolve2d(n, k, mode='same')
            md = scipy_signal.convolve2d(d, k, mode='same')
            sn = np.maximum(scipy_signal.convolve2d((n-mn)**2, k, mode='same'), 1e-10)
            sd = np.maximum(scipy_signal.convolve2d((d-md)**2, k, mode='same'), 1e-10)
            return float(np.clip(np.mean(np.sqrt(sd)/np.sqrt(sn)), 0, 1))
        except Exception:
            return float('nan')

    enl_n = _enl(image_norm)
    enl_d = _enl(denoised_norm)
    metrics = {
        'ENL_noisy':      round(enl_n, 4),
        'ENL_denoised':   round(enl_d, 4),
        'ENL_ratio':      round(enl_d / max(enl_n, 1e-10), 4),
        'EPI':            round(_epi(image_norm, denoised_norm), 6),
        'SSI':            round(_ssi(image_norm, denoised_norm), 6),
        'Noisy_mean':     round(float(image_norm[valid_mask].mean()), 6),
        'Denoised_mean':  round(float(denoised_norm[valid_mask].mean()), 6),
        'Noisy_std':      round(float(image_norm[valid_mask].std()),  6),
        'Denoised_std':   round(float(denoised_norm[valid_mask].std()), 6),
    }
    print(f"      ENL ×{metrics['ENL_ratio']:.2f}  │  "
          f"EPI {metrics['EPI']:.4f}  │  SSI {metrics['SSI']:.4f}")

    # ── 5. Save outputs ───────────────────────────────────────────────────────
    print("[4/4] Saving outputs…")
    stem = Path(input_tiff_path).stem

    tiff_path       = str(out_dir / f'{stem}_denoised.tif')
    png_path        = str(out_dir / f'{stem}_denoised.png')
    comparison_path = str(out_dir / f'{stem}_comparison.png')
    metrics_path    = str(out_dir / f'{stem}_metrics.txt')

    save_tiff(tiff_path, denoised_norm, profile)
    save_preview_png(denoised_norm, png_path,
                     title='SARDRN Denoised', valid_mask=valid_mask)
    save_comparison_png(image_norm, denoised_norm, comparison_path,
                        metrics=metrics, valid_mask=valid_mask)

    # Metrics text file
    with open(metrics_path, 'w') as f:
        f.write("SARDRN Despeckling Metrics\n")
        f.write("=" * 40 + "\n")
        for k, v in metrics.items():
            f.write(f"  {k:<20}: {v}\n")

    print(f"  ✓ GeoTIFF   → {tiff_path}")
    print(f"  ✓ PNG       → {png_path}")
    print(f"  ✓ Compare   → {comparison_path}")
    print(f"  ✓ Metrics   → {metrics_path}")

    gc.collect()
    if str(device) == 'cuda':
        torch.cuda.empty_cache()

    return {
        'tiff':       tiff_path,
        'png':        png_path,
        'comparison': comparison_path,
        'metrics':    metrics,
    }
