#!/usr/bin/env python3
"""
dr_fundus.py - Retinal fundus image analysis for diabetic retinopathy (DR) screening support.

Pipeline
--------
1. Pre-processing   : FOV mask, illumination correction, CLAHE, Ben-Graham colour enhancement
2. Vessel segment.  : multi-scale Frangi vesselness + hysteresis threshold + clean-up
3. Optic disc       : brightness x vessel-density localisation (excluded from lesion search)
4. Red lesions      : micro-aneurysms / haemorrhages (black-hat on green channel, vessels removed)
5. Bright lesions   : hard exudates (local-background subtraction + hysteresis)
6. Features + grade : handcrafted features -> rule-based triage OR trained classifier (APTOS)

Sub-commands
------------
  demo          run on a synthetic fundus image (no dataset needed)
  analyze       run on one image or a folder of images
  eval-drive    evaluate vessel segmentation against DRIVE ground truth
  train-aptos   train a DR-grade classifier on APTOS 2019 using the extracted features

RESEARCH / EDUCATIONAL USE ONLY - not a medical device, not for clinical diagnosis.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold, frangi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass
class Config:
    size: int = 1024              # resize longest side (0 = keep original resolution)
    # vessels (sigmas are defined for a ~540 px wide field of view and are rescaled)
    vessel_sigmas: tuple = (1.5, 2.0, 3.0, 4.0)
    vessel_low: float = 0.10      # hysteresis thresholds on normalised vesselness
    vessel_high: float = 0.30
    # red lesions (micro-aneurysms / haemorrhages)
    red_k: float = 3.0            # threshold = mean + k*std of black-hat response
    red_min_abs: float = 10.0
    # bright lesions (exudates)
    bright_k: float = 3.0
    bright_min_abs: float = 18.0


# --------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------


def load_image(path, size: int = 1024) -> np.ndarray:
    """Load any common image format (png/jpg/tif/gif) as RGB uint8, optionally resized."""
    rgb = np.array(Image.open(str(path)).convert("RGB"))
    return resize_longest(rgb, size)


def resize_longest(rgb: np.ndarray, size: int) -> np.ndarray:
    if not size:
        return rgb
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    if abs(s - 1) < 1e-6:
        return rgb
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=interp)


def _odd(n: int) -> int:
    n = int(n)
    return n + 1 if n % 2 == 0 else n


def _ellipse(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# --------------------------------------------------------------------------------------
# 1. Pre-processing
# --------------------------------------------------------------------------------------


def compute_fov_mask(rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Field-of-view (retina) mask: the dark border around the fundus disc is excluded."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 3)
    mask = (gray > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        mask = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    mask = ndi.binary_fill_holes(mask).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(7))
    return mask.astype(bool)


def erode_mask(mask: np.ndarray, px: float) -> np.ndarray:
    if px <= 0:
        return mask.copy()
    padded = np.pad(mask, 1, constant_values=False)
    dist = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
    return dist > px


def fill_outside(ch: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised-convolution blur: smooth `ch` using only pixels inside `mask`."""
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(ch * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    out = np.where(den > 1e-3, num / np.maximum(den, 1e-3), ch[mask].mean())
    return out.astype(np.float32)


@dataclass
class Prepped:
    rgb: np.ndarray          # resized RGB
    fov: np.ndarray          # retina mask
    roi: np.ndarray          # FOV eroded 2% of diameter   (lesion analysis)
    roi_v: np.ndarray        # FOV eroded 0.8% of diameter (vessel analysis)
    D: float                 # FOV diameter in px
    green_corr: np.ndarray   # illumination-corrected, contrast-stretched green channel (uint8)
    clahe: np.ndarray        # CLAHE-enhanced green channel (uint8)
    color_enh: np.ndarray    # Ben-Graham colour enhancement (RGB uint8)


def preprocess(rgb: np.ndarray, fov: np.ndarray | None = None) -> Prepped:
    if fov is None:
        fov = compute_fov_mask(rgb)
    ys, xs = np.where(fov)
    D = float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))

    # Green channel has the best vessel / lesion contrast.
    g = rgb[..., 1].astype(np.float32)
    mean_in = float(g[fov].mean())
    bg = fill_outside(g, fov, 0.05 * D)                  # slowly-varying illumination
    corr = np.where(fov, g - bg + mean_in, mean_in)
    lo, hi = np.percentile(corr[fov], (0.5, 99.5))
    corr = np.clip((corr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    green_corr = corr.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green_corr)
    clahe[~fov] = 0

    # Ben Graham's colour normalisation (popular in Kaggle DR challenges).
    blur = cv2.GaussianBlur(rgb, (0, 0), D / 30)
    enh = cv2.addWeighted(rgb, 4, blur, -4, 128)
    roi = erode_mask(fov, 0.02 * D)
    enh[~roi] = 0

    return Prepped(rgb, fov, roi, erode_mask(fov, 0.008 * D), D, green_corr, clahe, enh)


# --------------------------------------------------------------------------------------
# 2. Vessel segmentation
# --------------------------------------------------------------------------------------


def segment_vessels(pp: Prepped, cfg: Config):
    """Return (binary vessel mask, normalised vesselness map in [0,1], skeleton)."""
    scale = pp.D / 540.0
    g = pp.clahe.astype(np.float32) / 255.0
    g = np.where(pp.fov, g, g[pp.fov].mean())
    sigmas = [s * scale for s in cfg.vessel_sigmas]
    resp = frangi(g, sigmas=sigmas, black_ridges=True, beta=0.5, gamma=None)
    resp = np.where(pp.roi_v, resp, 0).astype(np.float32)
    norm = np.percentile(resp[pp.roi_v], 99)
    resp = np.clip(resp / max(norm, 1e-12), 0, 1)

    mask = apply_hysteresis_threshold(resp, cfg.vessel_low, cfg.vessel_high)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(1)).astype(bool)
    mask &= pp.roi_v
    mask = _drop_compact_components(mask, min_len=0.035 * pp.D)
    return mask, resp, skeletonize(mask)


def _drop_compact_components(mask: np.ndarray, min_len: float) -> np.ndarray:
    """Remove small / blob-like components (rings around exudates, speckle) - vessels are elongated."""
    lab = label(mask, connectivity=2)
    keep = np.zeros(lab.max() + 1, bool)
    for p in regionprops(lab):
        keep[p.label] = p.axis_major_length >= min_len
    return keep[lab]


# --------------------------------------------------------------------------------------
# 3. Optic disc
# --------------------------------------------------------------------------------------


def _minmax(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    lo, hi = x[m].min(), x[m].max()
    return np.where(m, (x - lo) / max(hi - lo, 1e-6), 0)


def locate_optic_disc(pp: Prepped, vessels: np.ndarray):
    """Optic disc = brightest large region, weighted towards where vessels converge."""
    D = pp.D
    inner = erode_mask(pp.fov, 0.05 * D)
    v = pp.rgb.max(axis=2).astype(np.float32)
    bright = cv2.GaussianBlur(v, (0, 0), 0.03 * D)
    vd = cv2.GaussianBlur(vessels.astype(np.float32), (0, 0), 0.05 * D)
    score = _minmax(bright, inner) * (0.5 + _minmax(vd, inner))
    cy, cx = np.unravel_index(np.argmax(np.where(inner, score, -1)), score.shape)

    # refine: connected bright region around the seed (fallback to nominal size)
    r = 0.085 * D
    sm = cv2.GaussianBlur(v, (0, 0), 0.008 * D)
    win = np.zeros_like(inner)
    yy, xx = np.ogrid[: v.shape[0], : v.shape[1]]
    win[(yy - cy) ** 2 + (xx - cx) ** 2 <= (2 * r) ** 2] = True
    ref = sm[cy, cx]
    reg = (sm > 0.88 * ref) & win & pp.fov
    lab = label(reg)
    if lab[cy, cx] > 0:
        comp = lab == lab[cy, cx]
        ys, xs = np.nonzero(comp)
        rr = float(np.sqrt(comp.sum() / np.pi))
        if 0.04 * D <= rr <= 0.12 * D:
            cy, cx, r = int(ys.mean()), int(xs.mean()), rr
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return mask, (int(cx), int(cy), float(r))


# --------------------------------------------------------------------------------------
# 4/5. Lesions
# --------------------------------------------------------------------------------------


def _vessel_exclusion(vessels, vresp, iters=2):
    return cv2.dilate(vessels.astype(np.uint8), _ellipse(1), iterations=iters).astype(bool)


def detect_red_lesions(pp: Prepped, vessels, vresp, od_mask, cfg: Config):
    """Micro-aneurysms (small) and haemorrhages (large): dark blobs in the green channel."""
    D = pp.D
    gc = cv2.GaussianBlur(pp.green_corr.astype(np.float32), (0, 0), max(0.8, 0.0012 * D))
    r = max(3, int(round(0.02 * D)))
    closed = cv2.morphologyEx(gc, cv2.MORPH_CLOSE, _ellipse(r))
    bh = closed - gc                                           # black-hat: dark structures

    od_dil = cv2.dilate(od_mask.astype(np.uint8), _ellipse(int(0.02 * D))).astype(bool)
    excl = _vessel_exclusion(vessels, vresp) | od_dil
    valid = erode_mask(pp.fov, 0.035 * D) & ~excl

    vals = bh[valid]
    thr = max(cfg.red_min_abs, float(vals.mean() + cfg.red_k * vals.std()))
    cand = (bh > thr) & valid
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(1)).astype(bool)

    min_area, max_area = max(8, 1e-5 * D * D), 1.5e-3 * D * D
    ma_area_max = 1e-4 * D * D
    lab = label(cand)
    ma = np.zeros_like(cand)
    hem = np.zeros_like(cand)
    items = []
    for p in regionprops(lab):
        if not (min_area <= p.area <= max_area):
            continue
        if p.area > 30 and (p.solidity < 0.6 or p.eccentricity > 0.95):
            continue                                           # elongated -> vessel remnant
        kind = "MA" if p.area <= ma_area_max else "HEM"
        (ma if kind == "MA" else hem)[lab == p.label] = True
        items.append(dict(kind=kind, y=float(p.centroid[0]), x=float(p.centroid[1]),
                          area=float(p.area)))
    return dict(ma=ma, hem=hem, items=items, thr=thr)


def detect_bright_lesions(pp: Prepped, vessels, vresp, od_mask, cfg: Config):
    """Hard exudates: bright blobs relative to a large median-filtered background."""
    D = pp.D
    gc = cv2.GaussianBlur(pp.green_corr.astype(np.float32), (0, 0), max(0.8, 0.0012 * D))
    bg = cv2.medianBlur(np.clip(gc, 0, 255).astype(np.uint8), _odd(0.06 * D)).astype(np.float32)
    diff = gc - bg

    od_dil = cv2.dilate(od_mask.astype(np.uint8), _ellipse(int(0.03 * D))).astype(bool)
    excl = _vessel_exclusion(vessels, vresp) | od_dil
    valid = erode_mask(pp.fov, 0.035 * D) & ~excl

    vals = diff[valid]
    thr = max(cfg.bright_min_abs, float(vals.mean() + cfg.bright_k * vals.std()))
    mask = apply_hysteresis_threshold(np.where(valid, diff, 0), thr * 0.5, thr)

    min_area = max(8, 1e-5 * D * D)
    lab = label(mask)
    out = np.zeros_like(mask)
    items = []
    for p in regionprops(lab):
        if p.area < min_area:
            continue
        out[lab == p.label] = True
        items.append(dict(kind="EX", y=float(p.centroid[0]), x=float(p.centroid[1]),
                          area=float(p.area)))
    return dict(mask=out, items=items, thr=thr)


# --------------------------------------------------------------------------------------
# 6. Features, quality, grading
# --------------------------------------------------------------------------------------

FEATURE_NAMES = [
    "vessel_density", "vessel_skel_density", "vessel_mean_width",
    "n_ma", "n_hem", "n_bright",
    "ma_area_frac", "hem_area_frac", "bright_area_frac",
    "max_hem_area", "max_bright_area", "red_quadrants", "bright_quadrants",
    "green_mean", "green_std", "sharpness",
]
GRADE_LABELS = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


def _quadrants(items, shape):
    cy, cx = shape[0] / 2, shape[1] / 2
    return len({(it["y"] > cy, it["x"] > cx) for it in items})


def extract_features(pp: Prepped, vessels, skeleton, red, bright) -> dict:
    fov_px = float(pp.fov.sum())
    sk = float(skeleton.sum())
    gc = pp.green_corr.astype(np.float32)
    lap = cv2.Laplacian(cv2.GaussianBlur(gc, (0, 0), 1.0), cv2.CV_32F)
    hem = [i for i in red["items"] if i["kind"] == "HEM"]
    f = dict(
        vessel_density=vessels.sum() / fov_px,
        vessel_skel_density=sk / pp.D,
        vessel_mean_width=vessels.sum() / max(sk, 1.0),
        n_ma=sum(i["kind"] == "MA" for i in red["items"]),
        n_hem=len(hem),
        n_bright=len(bright["items"]),
        ma_area_frac=red["ma"].sum() / fov_px,
        hem_area_frac=red["hem"].sum() / fov_px,
        bright_area_frac=bright["mask"].sum() / fov_px,
        max_hem_area=max([i["area"] for i in hem], default=0.0),
        max_bright_area=max([i["area"] for i in bright["items"]], default=0.0),
        red_quadrants=_quadrants(red["items"], pp.fov.shape),
        bright_quadrants=_quadrants(bright["items"], pp.fov.shape),
        green_mean=float(pp.rgb[..., 1][pp.fov].mean()),
        green_std=float(pp.rgb[..., 1][pp.fov].std()),
        sharpness=float(lap[pp.roi].var()),
    )
    return {k: float(f[k]) for k in FEATURE_NAMES}


def quality_check(f: dict) -> list:
    warn = []
    if f["green_mean"] < 25:
        warn.append("under-exposed")
    if f["green_mean"] > 215:
        warn.append("over-exposed")
    if f["sharpness"] < 2.0:
        warn.append("blurry / out of focus")
    if f["vessel_density"] < 0.02:
        warn.append("very few vessels detected (poor quality or segmentation failure)")
    return warn


def heuristic_grade(f: dict) -> dict:
    """
    Transparent, UNCALIBRATED rule-based triage loosely inspired by ICDR severity levels.
    Proliferative DR (neovascularisation) cannot be detected by this pipeline.
    For anything beyond a demo use the trained classifier (`train-aptos`).
    """
    red = f["n_ma"] + f["n_hem"]
    ex = f["n_bright"]
    if red <= 2 and ex == 0:
        g = 0
    elif red <= 10 and ex == 0:
        g = 1
    elif red > 40 or f["red_quadrants"] >= 4 and f["n_hem"] >= 8:
        g = 3
    else:
        g = 2
    return dict(grade=g, label=GRADE_LABELS[g], referable=g >= 2, source="rule-based (uncalibrated)")


# --------------------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------------------


@dataclass
class Analysis:
    pp: Prepped
    vessels: np.ndarray
    vessel_resp: np.ndarray
    skeleton: np.ndarray
    od_mask: np.ndarray
    od: tuple
    red: dict
    bright: dict
    features: dict
    quality: list
    grade: dict


def analyze_image(rgb: np.ndarray, cfg: Config | None = None, fov: np.ndarray | None = None,
                  model: dict | None = None) -> Analysis:
    cfg = cfg or Config()
    pp = preprocess(rgb, fov)
    vessels, vresp, skel = segment_vessels(pp, cfg)
    od_mask, od = locate_optic_disc(pp, vessels)
    # the bright disc rim triggers the vesselness filter - drop it from the vessel map
    rim = cv2.dilate(od_mask.astype(np.uint8), _ellipse(max(1, int(0.01 * pp.D)))).astype(bool)
    vessels = vessels & ~rim
    skel = skel & ~rim
    red = detect_red_lesions(pp, vessels, vresp, od_mask, cfg)
    bright = detect_bright_lesions(pp, vessels, vresp, od_mask, cfg)
    feats = extract_features(pp, vessels, skel, red, bright)
    grade = heuristic_grade(feats)
    if model is not None:
        x = np.array([[feats[k] for k in model["features"]]])
        proba = model["model"].predict_proba(x)[0]
        classes = list(model["model"].classes_)
        g = int(classes[int(np.argmax(proba))])
        grade = dict(grade=g, label=GRADE_LABELS[g], referable=g >= 2,
                     referable_probability=float(sum(p for c, p in zip(classes, proba) if c >= 2)),
                     source="trained classifier")
    return Analysis(pp, vessels, vresp, skel, od_mask, od, red, bright, feats,
                    quality_check(feats), grade)


# --------------------------------------------------------------------------------------
# Visualisation / saving
# --------------------------------------------------------------------------------------


def _circles(img, items, color, min_r=7):
    for it in items:
        r = int(max(min_r, np.sqrt(it["area"] / np.pi) + 5))
        cv2.circle(img, (int(it["x"]), int(it["y"])), r, color, 2)


def make_panel(res: Analysis, path: str, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pp = res.pp
    ves = cv2.cvtColor(pp.clahe, cv2.COLOR_GRAY2RGB)
    ves[res.vessels] = (0, 220, 255)
    les = pp.rgb.copy()
    cx, cy, r = res.od
    cv2.circle(les, (cx, cy), int(r), (255, 255, 0), 2)
    _circles(les, res.red["items"], (0, 90, 255))
    _circles(les, res.bright["items"], (0, 255, 0))

    fig, ax = plt.subplots(2, 3, figsize=(16, 10.5))
    panels = [
        (pp.rgb, "1. Original", None), (pp.color_enh, "2. Enhanced (Ben Graham)", None),
        (pp.clahe, "3. Green channel + CLAHE", "gray"),
        (ves, "4. Vessel segmentation", None),
        (les, "5. Lesions  (blue: MA/haemorrhage, green: exudate, yellow: optic disc)", None),
    ]
    for a, (im, t, cm) in zip(ax.ravel(), panels):
        a.imshow(im, cmap=cm)
        a.set_title(t, fontsize=10)
        a.axis("off")
    f, g = res.features, res.grade
    txt = (f"{title}\n\nTriage: {g['label']}  (grade {g['grade']})\n"
           f"Referable (>= moderate): {g['referable']}\nSource: {g['source']}\n")
    if "referable_probability" in g:
        txt += f"P(referable) = {g['referable_probability']:.2f}\n"
    txt += (f"\nMicro-aneurysms : {int(f['n_ma'])}\nHaemorrhages    : {int(f['n_hem'])}\n"
            f"Exudates        : {int(f['n_bright'])}\nVessel density  : {f['vessel_density']:.3f}\n"
            f"Mean vessel wid.: {f['vessel_mean_width']:.2f} px\n")
    if res.quality:
        txt += "\nQUALITY WARNING:\n  " + "\n  ".join(res.quality)
    txt += "\n\nResearch use only - not a diagnosis."
    ax[1, 2].text(0.02, 0.98, txt, va="top", family="monospace", fontsize=10)
    ax[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_outputs(res: Analysis, out_dir: str, name: str):
    os.makedirs(out_dir, exist_ok=True)
    b = Path(out_dir) / name
    make_panel(res, f"{b}_panel.png", name)
    cv2.imwrite(f"{b}_vessels.png", res.vessels.astype(np.uint8) * 255)
    cv2.imwrite(f"{b}_red_lesions.png", (res.red["ma"] | res.red["hem"]).astype(np.uint8) * 255)
    cv2.imwrite(f"{b}_exudates.png", res.bright["mask"].astype(np.uint8) * 255)
    cv2.imwrite(f"{b}_enhanced.png", cv2.cvtColor(res.pp.color_enh, cv2.COLOR_RGB2BGR))
    with open(f"{b}_report.json", "w") as fh:
        json.dump(dict(image=name, grade=res.grade, quality_warnings=res.quality,
                       features=res.features, optic_disc=dict(zip("xyr", res.od)),
                       lesions=res.red["items"] + res.bright["items"]), fh, indent=2)


# --------------------------------------------------------------------------------------
# Synthetic fundus (for the demo and for smoke tests)
# --------------------------------------------------------------------------------------


def make_synthetic_fundus(size: int = 768, seed: int = 0):
    """Crude synthetic fundus image + ground truth. Only for demo / testing the code path."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c, R = size / 2, size * 0.47
    dist = np.hypot(xx - c, yy - c) / R
    fov = dist <= 1
    img = np.stack([205 - 70 * dist ** 2, 95 - 40 * dist ** 2, 45 - 20 * dist ** 2], -1)
    low = cv2.resize(rng.normal(0, 1, (8, 8)).astype(np.float32), (size, size),
                     interpolation=cv2.INTER_CUBIC)
    img = img * (1 + 0.06 * low[..., None])

    od = (c + 0.45 * R, c - 0.05 * R)
    od_r = 0.085 * 2 * R
    vm = np.zeros((size, size), np.uint8)
    for k in range(9):
        ang = (k / 9) * 2 * np.pi + rng.normal(0, 0.15)
        x, y, th = od[0], od[1], ang
        for step in range(70):
            th += rng.normal(0, 0.12) + 0.01 * np.sin(step / 6)
            nx, ny = x + 7 * np.cos(th), y + 7 * np.sin(th)
            w = max(1, int(round(5 * (1 - step / 75))))
            cv2.line(vm, (int(x), int(y)), (int(nx), int(ny)), 255, w)
            x, y = nx, ny
            if np.hypot(x - c, y - c) > R * 0.97:
                break
    vm = (vm > 0) & fov
    vsoft = cv2.GaussianBlur(vm.astype(np.float32), (0, 0), 0.9)
    img = img * (1 - 0.55 * vsoft[..., None])

    odm = np.hypot(xx - od[0], yy - od[1]) < od_r
    odsoft = cv2.GaussianBlur(odm.astype(np.float32), (0, 0), 3)
    img = img * (1 - odsoft[..., None]) + odsoft[..., None] * np.array([250, 215, 140])
    img = img * (1 - 0.55 * vsoft[..., None] * (odsoft[..., None] < 0.5))

    lesions = []
    def spot(color, rad, kind):
        for _ in range(200):
            x, y = rng.uniform(c - R * 0.8, c + R * 0.8, 2)
            if (np.hypot(x - c, y - c) < R * 0.8 and np.hypot(x - od[0], y - od[1]) > od_r * 2
                    and not vm[int(y), int(x)] and
                    not vm[max(0, int(y) - 6):int(y) + 7, max(0, int(x) - 6):int(x) + 7].any()):
                m = cv2.GaussianBlur((np.hypot(xx - x, yy - y) < rad).astype(np.float32), (0, 0), 1)
                nonlocal img
                img = img * (1 - m[..., None]) + m[..., None] * np.array(color)
                lesions.append((kind, x, y, rad))
                return
    for _ in range(14):
        spot((120, 25, 20), rng.uniform(2.5, 3.5), "MA")
    for _ in range(4):
        spot((110, 20, 18), rng.uniform(7, 11), "HEM")
    for _ in range(9):
        spot((240, 215, 120), rng.uniform(3, 7), "EX")

    img = img + rng.normal(0, 2.5, img.shape)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    img[~fov] = 0
    return np.clip(img, 0, 255).astype(np.uint8), dict(vessels=vm, fov=fov, lesions=lesions)


# --------------------------------------------------------------------------------------
# Evaluation on DRIVE
# --------------------------------------------------------------------------------------


def _key(p: str) -> str:
    m = re.match(r"(\d+)", os.path.basename(p))
    return m.group(1) if m else os.path.basename(p)


def vessel_metrics(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> dict:
    p, g = pred[fov], gt[fov]
    tp, fp = int((p & g).sum()), int((p & ~g).sum())
    tn, fn = int((~p & ~g).sum()), int((~p & g).sum())
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
                dice=2 * tp / max(2 * tp + fp + fn, 1))


def evaluate_drive(img_dir, gt_dir, mask_dir, cfg: Config, out_dir=None):
    from sklearn.metrics import roc_auc_score
    cfg.size = 0                                          # evaluate at native resolution
    exts = ("tif", "tiff", "png", "jpg", "jpeg", "gif", "bmp")
    ls = lambda d: sorted(f for e in exts for f in glob.glob(os.path.join(d, f"*.{e}")))
    imgs = ls(img_dir)
    gts = {_key(p): p for p in ls(gt_dir)}
    masks = {_key(p): p for p in ls(mask_dir)} if mask_dir else {}
    tot = dict(tp=0, fp=0, tn=0, fn=0)
    rows, scores, labels = [], [], []
    rng = np.random.default_rng(0)
    for p in imgs:
        k = _key(p)
        if k not in gts:
            continue
        rgb = load_image(p, 0)
        gt = np.array(Image.open(gts[k]).convert("L")) > 127
        fov = (np.array(Image.open(masks[k]).convert("L")) > 127) if k in masks else None
        pp = preprocess(rgb, fov)
        ves, resp, _ = segment_vessels(pp, cfg)
        m = vessel_metrics(ves, gt, pp.fov)
        rows.append((os.path.basename(p), m))
        for kk in tot:
            tot[kk] += m[kk]
        idx = np.flatnonzero(pp.fov.ravel())
        idx = rng.choice(idx, min(len(idx), 40000), replace=False)
        scores.append(resp.ravel()[idx]); labels.append(gt.ravel()[idx])
        print(f"{os.path.basename(p):28s} Se={m['sensitivity']:.3f} Sp={m['specificity']:.3f} "
              f"Acc={m['accuracy']:.3f} Dice={m['dice']:.3f}")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, f"{k}_vessels.png"), ves.astype(np.uint8) * 255)
    if not rows:
        sys.exit("No matching image / ground-truth pairs found (match is by leading number).")
    tp, fp, tn, fn = tot["tp"], tot["fp"], tot["tn"], tot["fn"]
    auc = roc_auc_score(np.concatenate(labels), np.concatenate(scores))
    print("\nOVERALL  Se={:.3f}  Sp={:.3f}  Acc={:.3f}  Dice={:.3f}  AUC={:.3f}".format(
        tp / (tp + fn), tn / (tn + fp), (tp + tn) / (tp + tn + fp + fn), 2 * tp / (2 * tp + fp + fn), auc))


# --------------------------------------------------------------------------------------
# APTOS training (handcrafted features -> classifier)
# --------------------------------------------------------------------------------------


def _find_image(img_dir, id_code):
    for e in ("png", "jpg", "jpeg", "tif"):
        p = os.path.join(img_dir, f"{id_code}.{e}")
        if os.path.exists(p):
            return p
    return None


def _feature_worker(args):
    id_code, path, cfgd = args
    try:
        res = analyze_image(load_image(path, cfgd["size"]), Config(**{**cfgd, "vessel_sigmas": tuple(cfgd["vessel_sigmas"])}))
        return id_code, [res.features[k] for k in FEATURE_NAMES]
    except Exception as e:                                # noqa: BLE001
        print(f"  skipped {id_code}: {e}", file=sys.stderr)
        return id_code, None


def train_aptos(csv_path, img_dir, out_model, cfg: Config, workers=4, limit=0):
    import joblib
    from multiprocessing import Pool
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (cohen_kappa_score, confusion_matrix, roc_auc_score)
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    with open(csv_path) as fh:
        rows = [(r["id_code"], int(r["diagnosis"])) for r in csv.DictReader(fh)]
    if limit:
        rows = rows[:limit]
    jobs = [(i, _find_image(img_dir, i), asdict(cfg)) for i, _ in rows]
    jobs = [j for j in jobs if j[1]]
    labels = dict(rows)
    print(f"Extracting features from {len(jobs)} images with {workers} workers ...")
    with Pool(workers) as pool:
        out = pool.map(_feature_worker, jobs, chunksize=4)
    ids = [i for i, v in out if v is not None]
    X = np.array([v for _, v in out if v is not None])
    y = np.array([labels[i] for i in ids])

    clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=-1,
                                 class_weight="balanced_subsample", random_state=0)
    folds = max(2, min(5, int(np.bincount(y).min())))
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                              method="predict_proba")
    pred = proba.argmax(1)
    print(f"{folds}-fold CV  quadratic weighted kappa = %.3f   accuracy = %.3f" %
          (cohen_kappa_score(y, pred, weights="quadratic"), (pred == y).mean()))
    print("Referable DR (grade >= 2) AUC = %.3f" % roc_auc_score(y >= 2, proba[:, 2:].sum(1)))
    print("Confusion matrix (rows = truth):\n", confusion_matrix(y, pred))
    clf.fit(X, y)
    joblib.dump(dict(model=clf, features=FEATURE_NAMES, cfg=asdict(cfg)), out_model)
    print("Saved model ->", out_model)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run on a synthetic fundus image")
    d.add_argument("--out", default="results")

    a = sub.add_parser("analyze", help="analyse an image or a folder of images")
    a.add_argument("path")
    a.add_argument("--out", default="results")
    a.add_argument("--size", type=int, default=1024)
    a.add_argument("--model", help="joblib model produced by train-aptos")

    e = sub.add_parser("eval-drive", help="evaluate vessel segmentation on DRIVE")
    e.add_argument("--images", required=True)
    e.add_argument("--gt", required=True, help="folder with 1st_manual/*.gif")
    e.add_argument("--masks", help="folder with FOV masks (mask/*.gif)")
    e.add_argument("--out")

    t = sub.add_parser("train-aptos", help="train classifier on APTOS 2019")
    t.add_argument("--csv", required=True, help="train.csv (id_code, diagnosis)")
    t.add_argument("--images", required=True, help="train_images folder")
    t.add_argument("--model-out", default="dr_model.joblib")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--limit", type=int, default=0, help="use only first N images (quick test)")
    t.add_argument("--size", type=int, default=1024)

    args = ap.parse_args(argv)
    cfg = Config(size=getattr(args, "size", 1024))

    if args.cmd == "demo":
        rgb, gt = make_synthetic_fundus()
        res = analyze_image(rgb, cfg)
        save_outputs(res, args.out, "synthetic")
        m = vessel_metrics(res.vessels, gt["vessels"], res.pp.fov)
        print(f"Vessel segmentation vs synthetic ground truth: Se={m['sensitivity']:.2f} "
              f"Sp={m['specificity']:.2f} Dice={m['dice']:.2f}")
        print(f"True lesions  : MA={sum(l[0]=='MA' for l in gt['lesions'])}  "
              f"HEM={sum(l[0]=='HEM' for l in gt['lesions'])}  EX={sum(l[0]=='EX' for l in gt['lesions'])}")
        print("Detected      :", {k: int(res.features[k]) for k in ("n_ma", "n_hem", "n_bright")})
        print("Triage        :", res.grade["label"], "| outputs in", args.out)

    elif args.cmd == "analyze":
        import joblib
        model = joblib.load(args.model) if args.model else None
        p = Path(args.path)
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in
                       (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")) if p.is_dir() else [p]
        for f in files:
            res = analyze_image(load_image(f, cfg.size), cfg, model=model)
            save_outputs(res, args.out, f.stem)
            print(f"{f.name:30s} -> {res.grade['label']:16s} MA={int(res.features['n_ma'])} "
                  f"HEM={int(res.features['n_hem'])} EX={int(res.features['n_bright'])}"
                  + (f"  [{', '.join(res.quality)}]" if res.quality else ""))

    elif args.cmd == "eval-drive":
        evaluate_drive(args.images, args.gt, args.masks, cfg, args.out)

    elif args.cmd == "train-aptos":
        train_aptos(args.csv, args.images, args.model_out, cfg, args.workers, args.limit)


if __name__ == "__main__":
    main()
