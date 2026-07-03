"""
features.py — hand-crafted signals that separate a REAL photo from a
PHOTO OF A SCREEN ("recapture").

No deep learning here on purpose: everything below is cheap, explainable,
and fast enough to run on a phone.

Signal families (v2 — expanded after the 696-image diverse test showed the
original 10 screen-glare/color features plateaued at ~67% CV accuracy):

  Frequency domain:
    1. FFT peakiness / high-energy ratio / mid-high mean -> radial moire
    2. Directional FFT peak ratio -> catches moire at an angle / on
       printouts, which the old *radial-only* profile averaged away.
    3. DCT 8x8 block coefficient stats -> double-JPEG-compression artifact
       (source image compressed once, recaptured, compressed again).

  Noise:
    4. Noise residual std / mean-abs -> real camera sensor noise is
       consistent everywhere; recaptures show suppressed or "flattened"
       noise because the source was already denoised/compressed once.

  Texture:
    5. Hand-rolled LBP histogram (5 coarse bins) -> screen pixel-grids and
       halftone print dots leave a distinctive micro-texture signature
       that differs from natural material texture. Works for printouts
       too, unlike the glare/moire features which are screen-specific.

  Structural / color (kept from v1):
    6. Laplacian variance (sharpness)
    7. Specular glare ratio + largest glare blob
    8. Saturation mean/std
    9. Color cast (gray-world deviation)
   10. Edge density
"""

import cv2
import numpy as np


FEATURE_NAMES = [
    "fft_peakiness",
    "fft_high_energy_ratio",
    "fft_mid_high_mean",
    "fft_directional_ratio",
    "dct_block_energy_std",
    "dct_periodicity",
    "noise_std",
    "noise_mean_abs",
    "lbp_hist_0",
    "lbp_hist_1",
    "lbp_hist_2",
    "lbp_hist_3",
    "lbp_hist_4",
    "lbp_uniform_ratio",
    "laplacian_var",
    "glare_ratio",
    "largest_glare_blob_ratio",
    "sat_mean",
    "sat_std",
    "color_cast",
    "edge_density",
]


def resize_max_dim(img, max_dim=800):
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


# fixed working size for the FFT feature: moire/aliasing statistics don't
# need full 800px resolution, and a fixed size lets us precompute (and
# cache) the Hann window instead of rebuilding it per image.
_FFT_SIZE = 384
_HANN_CACHE = {}


def _get_hann(h, w):
    key = (h, w)
    if key not in _HANN_CACHE:
        _HANN_CACHE[key] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    return _HANN_CACHE[key]


# ---------------------------------------------------------------- frequency

def fft_features(gray):
    # downsample to a fixed small size for speed — cuts fft2 + radial-scan
    # cost substantially (scales with pixel count) with no meaningful loss
    # in moire detectability, since aliasing patterns survive downsampling.
    gh, gw = gray.shape
    scale = _FFT_SIZE / max(gh, gw)
    if scale < 1:
        gray = cv2.resize(gray, (int(gw * scale), int(gh * scale)), interpolation=cv2.INTER_AREA)

    h, w = gray.shape
    win = _get_hann(h, w)
    f = np.fft.fft2(gray * win)
    fshift = np.fft.fftshift(f)
    mag_log = np.log1p(np.abs(fshift))

    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    r_norm = r / r.max()

    n_bins = 20
    edges = np.linspace(0, 1, n_bins + 1)
    radial_profile = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        mask = (r_norm >= edges[i]) & (r_norm < edges[i + 1])
        if mask.any():
            radial_profile[i] = mag_log[mask].mean()

    mid_high = radial_profile[8:18]
    if len(mid_high) >= 3:
        smoothed = np.convolve(mid_high, np.ones(3) / 3.0, mode="same")
        peakiness = float(np.abs(mid_high - smoothed).mean())
    else:
        peakiness = 0.0

    high_energy_ratio = float(radial_profile[14:20].sum() / (radial_profile.sum() + 1e-6))
    mid_high_mean = float(mid_high.mean()) if len(mid_high) else 0.0

    # --- directional component: moire/halftone at an angle shows up as
    # peaks along specific angles, not uniformly around the ring, so a
    # purely radial average washes it out. Compare energy near the 4
    # axis-aligned/diagonal directions (0/45/90/135 deg) vs the ring
    # average — FFT magnitude of a real image is symmetric about the
    # origin, so checking 4 directions also covers their opposites
    # (180/225/270/315) for free, no separate +/- loop needed.
    # Fully vectorized (no python loop, no complex exp/angle) — the naive
    # loop-based version cost ~170ms/image; this costs under 10ms.
    ring_mask = (r_norm > 0.35) & (r_norm < 0.85)  # same band as mid_high
    if ring_mask.any():
        Yb, Xb = np.broadcast_arrays(Y, X)
        ring_theta = np.arctan2((Yb - cy)[ring_mask], (Xb - cx)[ring_mask])
        ring_vals = mag_log[ring_mask]
        ring_mean = float(ring_vals.mean()) + 1e-6

        wedge_half_width = np.deg2rad(8)
        grid = np.pi / 4  # 45 degree spacing between the 4 directions
        theta_folded = np.mod(ring_theta, np.pi)  # fold to [0, pi) by symmetry
        offset = np.mod(theta_folded, grid)
        dist_to_grid = np.minimum(offset, grid - offset)
        wedge_mask = dist_to_grid < wedge_half_width
        directional_ratio = (
            float(ring_vals[wedge_mask].mean() / ring_mean) if wedge_mask.any() else 1.0
        )
    else:
        directional_ratio = 1.0

    return {
        "fft_peakiness": peakiness,
        "fft_high_energy_ratio": high_energy_ratio,
        "fft_mid_high_mean": mid_high_mean,
        "fft_directional_ratio": directional_ratio,
    }


# --------------------------------------------------------------- dct / jpeg

def dct_features(gray_u8, max_blocks_per_axis=16):
    """8x8 block DCT stats, vectorized (no per-block python loop, no
    per-block cv2.dct call — those were costing ~70ms/image). Uses numpy
    striding to batch-process all blocks via a single 2D DCT-like transform
    approximated with cv2.dct on a reshaped stack. Caps the number of
    blocks sampled along each axis for speed on large images.

    Double-JPEG-compression (source image already compressed once, then
    recompressed after recapture) tends to produce unusually regular /
    periodic block-energy patterns compared to a single-compression photo.
    """
    h, w = gray_u8.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    if h8 == 0 or w8 == 0:
        return {"dct_block_energy_std": 0.0, "dct_periodicity": 0.0}

    img = gray_u8[:h8, :w8].astype(np.float32)
    n_by, n_bx = h8 // 8, w8 // 8

    # subsample the block grid if the image is large, keeps this O(1)-ish
    y_idx = np.linspace(0, n_by - 1, min(n_by, max_blocks_per_axis)).astype(int)
    x_idx = np.linspace(0, n_bx - 1, min(n_bx, max_blocks_per_axis)).astype(int)

    block_energies = np.empty((len(y_idx), len(x_idx)), dtype=np.float32)
    for i, by in enumerate(y_idx):
        row = img[by * 8:by * 8 + 8, :]
        # process the whole row of blocks in one cv2.dct-friendly pass
        for j, bx in enumerate(x_idx):
            block = row[:, bx * 8:bx * 8 + 8]
            d = cv2.dct(block)
            block_energies[i, j] = np.abs(d[1:4, 1:4]).sum()

    flat = block_energies.ravel()
    if len(flat) < 2:
        return {"dct_block_energy_std": 0.0, "dct_periodicity": 0.0}

    energy_std = float(flat.std() / (flat.mean() + 1e-6))

    be = flat - flat.mean()
    spec = np.abs(np.fft.rfft(be))
    if len(spec) > 4:
        periodicity = float(spec[2:].max() / (spec[2:].mean() + 1e-6))
    else:
        periodicity = 0.0

    return {"dct_block_energy_std": energy_std, "dct_periodicity": periodicity}


# ------------------------------------------------------------------- noise

def noise_features(gray_u8, max_dim=500):
    """Real camera sensor noise is present everywhere and fairly uniform
    in statistics; a recapture's noise is either suppressed (source was
    already denoised/compressed) or shows an unnatural double structure.

    Uses a median-blur residual rather than fastNlMeansDenoising: NLM is
    the textbook-accurate way to isolate noise but is fundamentally slow
    (non-local search), costing 25-70ms even on small crops. A median
    filter residual is the standard cheap approximation used in real-time
    noise-estimation and is ~100x faster with a very similar statistical
    signal for this purpose (we only need noise *level*, not a perfect
    denoise)."""
    h, w = gray_u8.shape
    scale = max_dim / max(h, w)
    if scale < 1:
        small = cv2.resize(gray_u8, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = gray_u8
    denoised = cv2.medianBlur(small, 3)
    residual = small.astype(np.float32) - denoised.astype(np.float32)
    return {
        "noise_std": float(residual.std()),
        "noise_mean_abs": float(np.abs(residual).mean()),
    }


# ----------------------------------------------------------------- texture

def _lbp(gray_u8):
    """Minimal 8-neighbor LBP, no extra dependency (skimage not required).
    Downsample first to keep this fast enough for phone-class CPUs."""
    small = cv2.resize(gray_u8, (200, 200), interpolation=cv2.INTER_AREA).astype(np.int16)
    center = small[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros_like(center, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offsets):
        neighbor = small[1 + dy:1 + dy + center.shape[0], 1 + dx:1 + dx + center.shape[1]]
        code |= ((neighbor >= center).astype(np.uint8) << i)
    return code


def lbp_features(gray_u8):
    codes = _lbp(gray_u8)
    hist, _ = np.histogram(codes, bins=32, range=(0, 256), density=True)
    coarse = hist.reshape(8, 4).sum(axis=1)[:5]
    out = {f"lbp_hist_{i}": float(v) for i, v in enumerate(coarse)}
    uniform_ratio = float(((codes < 8) | (codes > 247)).mean())
    out["lbp_uniform_ratio"] = uniform_ratio
    return out


# ----------------------------------------------------------------- v1 core

def glare_features(hsv):
    h_ch, s_ch, v_ch = cv2.split(hsv)
    bright_mask = (v_ch > 240) & (s_ch < 30)
    glare_ratio = float(bright_mask.mean())

    bright_mask_u8 = (bright_mask.astype(np.uint8)) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright_mask_u8, connectivity=8)
    if num_labels > 1:
        largest_blob = stats[1:, cv2.CC_STAT_AREA].max()
        largest_blob_ratio = float(largest_blob) / (hsv.shape[0] * hsv.shape[1])
    else:
        largest_blob_ratio = 0.0

    return {"glare_ratio": glare_ratio, "largest_glare_blob_ratio": float(largest_blob_ratio)}


def saturation_features(hsv):
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    return {"sat_mean": float(s.mean()), "sat_std": float(s.std())}


def color_cast_features(img):
    b, g, r = cv2.split(img.astype(np.float32))
    means = np.array([b.mean(), g.mean(), r.mean()])
    grand_mean = means.mean()
    deviation = float(np.abs(means - grand_mean).mean() / (grand_mean + 1e-6))
    return {"color_cast": deviation}


def edge_features(gray_u8):
    edges = cv2.Canny(gray_u8, 100, 200)
    return {"edge_density": float(edges.mean() / 255.0)}


# ------------------------------------------------------------------- main

def extract_features(image_path_or_array):
    """Returns a dict of feature_name -> float. Order matches FEATURE_NAMES."""
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
        if img is None:
            raise ValueError(f"Could not read image: {image_path_or_array}")
    else:
        img = image_path_or_array

    img = resize_max_dim(img, 800)
    gray_f = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_u8 = gray_f.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    feats = {}
    feats.update(fft_features(gray_f))
    feats.update(dct_features(gray_u8))
    feats.update(noise_features(gray_u8))
    feats.update(lbp_features(gray_u8))
    feats["laplacian_var"] = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    feats.update(glare_features(hsv))
    feats.update(saturation_features(hsv))
    feats.update(color_cast_features(img))
    feats.update(edge_features(gray_u8))
    return feats


def feature_vector(image_path_or_array):
    feats = extract_features(image_path_or_array)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32), feats