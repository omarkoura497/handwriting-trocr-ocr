"""Page cleaning, deskewing, and line segmentation for handwritten sheets.

Extracted from Handwriting_TrOCR_Colab.ipynb so the Gradio UI and Colab notebook
use identical image preprocessing.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


def load_page(image_or_path, max_side: int = 2600) -> np.ndarray:
    """Load an image path or PIL.Image, fix EXIF rotation, resize, and convert to grayscale."""
    if isinstance(image_or_path, Image.Image):
        im = ImageOps.exif_transpose(image_or_path).convert("RGB")
    else:
        im = ImageOps.exif_transpose(Image.open(image_or_path)).convert("RGB")
    w, h = im.size
    scale = max_side / max(w, h)
    if scale < 1:
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)


def normalize_light(gray: np.ndarray) -> np.ndarray:
    """Remove shadows and uneven lighting by dividing by estimated paper background."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def ink_mask(norm: np.ndarray) -> tuple[np.ndarray, float]:
    """Return binary ink mask with ruled notebook lines and specks removed."""
    t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(t, 110, 200))
    ink = (norm < t).astype(np.uint8)
    H, W = ink.shape

    kw = max(40, W // 12)
    horiz = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    )
    loose = (norm < min(238, t + 70)).astype(np.uint8)
    kw2 = max(60, W // 7)
    horiz2 = cv2.morphologyEx(
        loose, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kw2, 1))
    )
    ink = ink & ~cv2.dilate(horiz | horiz2, np.ones((5, 1), np.uint8))

    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        _, _, w, h, a = st[i]
        keep[i] = (a >= 12) and (h < 0.10 * H) and (w < 0.35 * W)
    return keep[lab].astype(np.uint8), t


def _rot_profile_score(ink_small: np.ndarray, ang: float) -> float:
    H, W = ink_small.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    r = cv2.warpAffine(ink_small, M, (W, H))
    p = r.sum(1).astype(np.float32)
    return float(p.var())


def fix_orientation_and_skew(norm: np.ndarray) -> np.ndarray:
    """Rotate sideways pages upright and deskew by up to +/-8 degrees."""
    ink, _ = ink_mask(norm)
    s = 700 / max(ink.shape)
    small = cv2.resize(ink * 255, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small = (small > 40).astype(np.uint8)
    if small.sum(0).var() > small.sum(1).var() * 1.3:
        norm = np.rot90(norm).copy()
        small = np.rot90(small).copy()

    angs = np.arange(-8, 8.1, 1.0)
    best = max(angs, key=lambda a: _rot_profile_score(small, float(a)))
    angs = np.arange(best - 1, best + 1.01, 0.25)
    best = max(angs, key=lambda a: _rot_profile_score(small, float(a)))

    H, W = norm.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), float(best), 1.0)
    return cv2.warpAffine(norm, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)


def _split_tall(prof: np.ndarray, med_h: float) -> list[tuple[int, int]]:
    h = len(prof)
    n = int(round(h / med_h))
    if n <= 1:
        return [(0, h)]
    sm = gaussian_filter1d(prof.astype(np.float32), max(2, med_h / 6))
    peaks, _ = find_peaks(sm, distance=max(3, int(med_h * 0.6)), height=sm.max() * 0.15)
    if len(peaks) <= 1:
        return [(0, h)]
    cuts = (
        [0]
        + [int(a + np.argmin(sm[a : b + 1])) for a, b in zip(peaks[:-1], peaks[1:])]
        + [h]
    )
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 3]


def split_lines(norm: np.ndarray) -> list[np.ndarray]:
    """Segment an upright cleaned page into line images (uint8 grayscale, top to bottom)."""
    ink, _ = ink_mask(norm)
    H, W = ink.shape
    ink[:, : int(0.02 * W)] = 0
    ink[:, int(0.98 * W) :] = 0
    ink[: int(0.01 * H)] = 0
    ink[int(0.99 * H) :] = 0

    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 6:
        return []

    hh = st[1:, cv2.CC_STAT_HEIGHT]
    ww = st[1:, cv2.CC_STAT_WIDTH]
    aa = st[1:, cv2.CC_STAT_AREA]
    good = (hh >= 10) & (aa >= 30) & (ww <= 6 * hh)
    hm = float(np.median(hh[good])) if good.sum() >= 5 else 20.0
    hm = max(hm, 8.0)

    kw, kh = int(max(25, 5 * hm)), int(max(3, 0.3 * hm))
    smear = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    m, slab, sst, _ = cv2.connectedComponentsWithStats(smear, connectivity=8)
    boxes = [(sst[i, 0], sst[i, 1], sst[i, 2], sst[i, 3], i) for i in range(1, m)]
    if not boxes:
        return []

    wide_h = [b[3] for b in boxes if b[2] > 0.15 * W]
    med_h = float(np.median(wide_h)) if wide_h else float(np.median([b[3] for b in boxes]))
    med_h = min(med_h, 2.4 * hm)

    ink_d = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=1)
    pieces = []
    for x, y, w, h, i in boxes:
        blob = slab[y : y + h, x : x + w] == i
        own = blob & (ink_d[y : y + h, x : x + w] > 0)
        if own.sum() < 40:
            continue
        rows = own.sum(1)
        for a, b in _split_tall(rows, med_h) if h > 1.7 * med_h else [(0, h)]:
            sub = own[a:b]
            ys, xs = np.nonzero(sub)
            if len(xs) < 40:
                continue
            y0, y1, x0, x1 = ys.min() + a, ys.max() + a + 1, xs.min(), xs.max() + 1
            if (x1 - x0) < 2.0 * hm or (y1 - y0) < 0.5 * hm:
                continue
            crop = np.where(
                own[y0:y1, x0:x1], norm[y + y0 : y + y1, x + x0 : x + x1], 255
            ).astype(np.uint8)
            pad = int(0.25 * hm)
            crop = cv2.copyMakeBorder(
                crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
            )
            pieces.append((y + (y0 + y1) / 2, crop))

    pieces.sort(key=lambda p: p[0])
    return [c for _, c in pieces]
