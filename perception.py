"""Metric paper/card perspective calibration and shadow-invariant key segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage

np.seterr(all="ignore")

US_LETTER_MM = (279.4, 215.9)   # 11.0" x 8.5" (landscape width, height)
ISO_CARD_MM = (85.60, 53.98)    # Standard ID-1 credit/reference card


@dataclass
class PaperCalibration:
    corners_px: np.ndarray          # (4, 2) float64 [TL, TR, BR, BL] in source image pixels
    width_mm: float                 # Physical sheet width (mm)
    height_mm: float                # Physical sheet height (mm)
    px_per_mm: float                # Rectified image resolution (px/mm)
    rectified_rgb: np.ndarray       # (H, W, 3) float32 top-down metric image
    homography_dst_to_src: np.ndarray
    aspect_observed: float
    aspect_expected: float
    confidence: float
    tilt_deg: float
    card_detected: bool = False
    card_scale_agreement: Optional[float] = None
    mode: str = "letter_8.5x11"     # 'letter_8.5x11' | 'square_grid' | 'manual'


def otsu_threshold(values: np.ndarray) -> float:
    hist, bin_edges = np.histogram(values.ravel(), bins=256)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mu1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-9)
    mu2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-9))[::-1]
    var_between = w1[:-1] * w2[1:] * (mu1[:-1] - mu2[1:]) ** 2
    return float(centers[int(np.argmax(var_between))])


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 vertices as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    # Sort by y first to separate top pair from bottom pair reliably even under perspective
    y_order = pts[np.argsort(pts[:, 1])]
    top_pair = y_order[:2]
    bot_pair = y_order[2:]
    tl, tr = top_pair[np.argsort(top_pair[:, 0])]
    bl, br = bot_pair[np.argsort(bot_pair[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def _fit_edge_line_irls(
    boundary_pts: np.ndarray, p1: np.ndarray, p2: np.ndarray, band_px: float = 10.0
) -> Optional[Tuple[np.ndarray, float]]:
    vec = p2 - p1
    length = float(np.hypot(vec[0], vec[1]))
    if length < 20.0:
        return None
    u = vec / length
    n = np.array([-u[1], u[0]], dtype=np.float64)
    rel = boundary_pts - p1
    along = rel[:, 0] * u[0] + rel[:, 1] * u[1]
    perp = rel[:, 0] * n[0] + rel[:, 1] * n[1]
    sel = (along > 0.08 * length) & (along < 0.92 * length) & (np.abs(perp) < band_px)
    epts = boundary_pts[sel]
    if len(epts) < 12:
        return None

    weights = np.ones(len(epts), dtype=np.float64)
    normal = n.copy()
    c = -float(normal[0] * p1[0] + normal[1] * p1[1])
    for _ in range(6):
        w_sum = np.sum(weights)
        mean = np.sum(epts * weights[:, None], axis=0) / max(w_sum, 1e-9)
        centered = epts - mean
        w_centered = centered * weights[:, None]
        cov = np.array(
            [
                [np.sum(w_centered[:, 0] * centered[:, 0]), np.sum(w_centered[:, 0] * centered[:, 1])],
                [np.sum(w_centered[:, 1] * centered[:, 0]), np.sum(w_centered[:, 1] * centered[:, 1])],
            ],
            dtype=np.float64,
        )
        _, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]
        c = -float(normal[0] * mean[0] + normal[1] * mean[1])
        resid = np.abs(epts[:, 0] * normal[0] + epts[:, 1] * normal[1] + c)
        weights = 1.0 / np.maximum(resid, 0.4)
    return normal, c


def _intersect_lines(
    l1: Tuple[np.ndarray, float], l2: Tuple[np.ndarray, float]
) -> Optional[np.ndarray]:
    A = np.array([l1[0], l2[0]], dtype=np.float64)
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    b = np.array([-l1[1], -l2[1]], dtype=np.float64)
    return np.linalg.solve(A, b)


def detect_paper_quad(rgb: np.ndarray) -> Tuple[np.ndarray, float, str]:
    """Detect the 4 corners of an 8.5x11 sheet (or legacy square calibration grid).

    Returns (corners_4x2, confidence, mode).
    """
    h, w, _ = rgb.shape
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    chroma = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    # White/neutral paper has strong blue channel and low color saturation compared to desks/wood/cork
    paper_score = B - 0.55 * chroma
    thresh = otsu_threshold(paper_score)
    mask = paper_score > thresh

    labeled, ncomp = ndimage.label(mask)
    if ncomp > 0:
        sizes = ndimage.sum(mask, labeled, range(1, ncomp + 1))
        best_idx = int(np.argmax(sizes)) + 1
        paper_mask = ndimage.binary_fill_holes(labeled == best_idx)
        coverage = float(paper_mask.mean())
    else:
        paper_mask = np.zeros((h, w), dtype=bool)
        coverage = 0.0

    # Check if the sheet touches all 4 image borders (meaning image is zoomed inside paper or legacy grid)
    touches_borders = (
        paper_mask[0, :].mean() > 0.5
        and paper_mask[-1, :].mean() > 0.5
        and paper_mask[:, 0].mean() > 0.5
        and paper_mask[:, -1].mean() > 0.5
    )

    if 0.12 <= coverage <= 0.94 and not touches_borders:
        eroded = ndimage.binary_erosion(paper_mask)
        by, bx = np.where(paper_mask ^ eroded)
        pts = np.column_stack([bx, by]).astype(np.float64)
        s = pts[:, 0] + pts[:, 1]
        d = pts[:, 0] - pts[:, 1]
        init = order_quad_points(
            np.array(
                [pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]]
            )
        )
        band = max(6.0, 0.012 * max(h, w))
        l_top = _fit_edge_line_irls(pts, init[0], init[1], band)
        l_right = _fit_edge_line_irls(pts, init[1], init[2], band)
        l_bot = _fit_edge_line_irls(pts, init[2], init[3], band)
        l_left = _fit_edge_line_irls(pts, init[3], init[0], band)
        if l_top and l_right and l_bot and l_left:
            tl = _intersect_lines(l_top, l_left)
            tr = _intersect_lines(l_top, l_right)
            br = _intersect_lines(l_bot, l_right)
            bl = _intersect_lines(l_bot, l_left)
            if all(p is not None for p in (tl, tr, br, bl)):
                refined = order_quad_points(np.array([tl, tr, br, bl]))
                return refined, 0.97, "letter_8.5x11"
        return init, 0.82, "letter_8.5x11"

    # Fallback: detect dark printed frame / legacy square grid inside bright background
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    edges = np.hypot(gx, gy)
    edge_mask = edges > np.percentile(edges, 92)
    edge_mask = ndimage.binary_closing(edge_mask, structure=np.ones((5, 5)))
    filled = ndimage.binary_fill_holes(edge_mask)
    flab, fn = ndimage.label(filled)
    if fn > 0:
        fsizes = ndimage.sum(filled, flab, range(1, fn + 1))
        fbest = filled == (int(np.argmax(fsizes)) + 1)
        if float(fbest.mean()) > 0.15:
            er = ndimage.binary_erosion(fbest)
            by, bx = np.where(fbest ^ er)
            pts = np.column_stack([bx, by]).astype(np.float64)
            s = pts[:, 0] + pts[:, 1]
            d = pts[:, 0] - pts[:, 1]
            quad = order_quad_points(
                np.array(
                    [pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]]
                )
            )
            w_avg = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
            h_avg = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))
            ratio = max(w_avg, h_avg) / max(min(w_avg, h_avg), 1.0)
            mode = "square_grid" if ratio < 1.12 else "letter_8.5x11"
            return quad, 0.78, mode

    # Safe margin fallback
    pad_x, pad_y = 0.08 * w, 0.08 * h
    fallback = np.array(
        [[pad_x, pad_y], [w - pad_x, pad_y], [w - pad_x, h - pad_y], [pad_x, h - pad_y]],
        dtype=np.float64,
    )
    return fallback, 0.35, "letter_8.5x11"


def compute_homography_dst_to_src(src_quad: np.ndarray, dst_quad: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective matrix mapping rectified (u, v) -> original image (x, y)."""
    A = []
    b = []
    for (x, y), (u, v) in zip(src_quad, dst_quad):
        A.append([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x])
        A.append([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y])
        b.extend([x, y])
    h = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64
    )


def warp_perspective_rgb(
    rgb: np.ndarray, H_dst_to_src: np.ndarray, out_w: int, out_h: int
) -> np.ndarray:
    uu, vv = np.meshgrid(
        np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32)
    )
    denom = H_dst_to_src[2, 0] * uu + H_dst_to_src[2, 1] * vv + H_dst_to_src[2, 2]
    xx = (H_dst_to_src[0, 0] * uu + H_dst_to_src[0, 1] * vv + H_dst_to_src[0, 2]) / denom
    yy = (H_dst_to_src[1, 0] * uu + H_dst_to_src[1, 1] * vv + H_dst_to_src[1, 2]) / denom
    channels = [
        ndimage.map_coordinates(rgb[:, :, c], [yy, xx], order=1, mode="nearest")
        for c in range(3)
    ]
    return np.stack(channels, axis=-1)


def detect_optional_reference_card(
    rectified_rgb: np.ndarray, px_per_mm: float, key_mask: np.ndarray
) -> Tuple[bool, Optional[float]]:
    """Check if an ISO ID-1 credit/reference card (85.60 x 53.98 mm) is also placed on the sheet."""
    h, w, _ = rectified_rgb.shape
    margin = int(round(4.0 * px_per_mm))
    R, G, B = rectified_rgb[:, :, 0], rectified_rgb[:, :, 1], rectified_rgb[:, :, 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    inner = lum[margin : h - margin, margin : w - margin]
    bg_lum = float(np.percentile(inner, 75))
    non_paper = (np.abs(lum - bg_lum) > 22.0) & (~ndimage.binary_dilation(key_mask, iterations=5))
    non_paper[:margin, :] = False
    non_paper[-margin:, :] = False
    non_paper[:, :margin] = False
    non_paper[:, -margin:] = False

    labeled, n = ndimage.label(non_paper)
    if n == 0:
        return False, None
    expected_area_mm2 = ISO_CARD_MM[0] * ISO_CARD_MM[1]  # ~4621 mm^2
    sizes = ndimage.sum(non_paper, labeled, range(1, n + 1))
    slices = ndimage.find_objects(labeled)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        # Fast bounding-box pre-filter before hole filling
        bh = (slc[0].stop - slc[0].start) / px_per_mm
        bw = (slc[1].stop - slc[1].start) / px_per_mm
        if bw * bh < 0.65 * expected_area_mm2 or bw * bh > 2.2 * expected_area_mm2:
            continue
        sub = ndimage.binary_fill_holes(labeled[slc] == idx)
        area_mm2 = float(sub.sum()) / (px_per_mm ** 2)
        if 0.78 * expected_area_mm2 <= area_mm2 <= 1.22 * expected_area_mm2:
            long_mm, short_mm = max(bw, bh), min(bw, bh)
            if abs(long_mm - ISO_CARD_MM[0]) < 4.5 and abs(short_mm - ISO_CARD_MM[1]) < 4.0:
                scale_ratio = 0.5 * (long_mm / ISO_CARD_MM[0] + short_mm / ISO_CARD_MM[1])
                return True, round(float(scale_ratio), 4)
    return False, None


def calibrate_sheet(
    rgb: np.ndarray,
    custom_corners_px: Optional[List[List[float]]] = None,
    paper_width_in: float = 11.0,
    paper_height_in: float = 8.5,
    px_per_mm: float = 7.0,
) -> PaperCalibration:
    """Detect or apply 4 paper corners and rectify into a true-scale top-down metric plane."""
    if custom_corners_px is not None and len(custom_corners_px) == 4:
        corners = order_quad_points(np.asarray(custom_corners_px, dtype=np.float64))
        conf = 0.99
        mode = "manual"
    else:
        corners, conf, mode = detect_paper_quad(rgb)

    w_top = float(np.linalg.norm(corners[1] - corners[0]))
    w_bot = float(np.linalg.norm(corners[2] - corners[3]))
    h_left = float(np.linalg.norm(corners[3] - corners[0]))
    h_right = float(np.linalg.norm(corners[2] - corners[1]))
    w_avg = 0.5 * (w_top + w_bot)
    h_avg = 0.5 * (h_left + h_right)

    long_mm = max(paper_width_in, paper_height_in) * 25.4
    short_mm = min(paper_width_in, paper_height_in) * 25.4

    if mode == "square_grid":
        # Legacy 152.4 mm (6 inch) square display grid fallback
        sheet_w_mm, sheet_h_mm = 152.4, 152.4
    elif w_avg >= h_avg:
        sheet_w_mm, sheet_h_mm = long_mm, short_mm
    else:
        sheet_w_mm, sheet_h_mm = short_mm, long_mm

    out_w = int(round(sheet_w_mm * px_per_mm))
    out_h = int(round(sheet_h_mm * px_per_mm))
    dst_quad = np.array(
        [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
        dtype=np.float64,
    )
    H = compute_homography_dst_to_src(corners, dst_quad)
    rectified = warp_perspective_rgb(rgb, H, out_w, out_h)

    aspect_obs = max(w_avg, h_avg) / max(min(w_avg, h_avg), 1.0)
    aspect_exp = max(sheet_w_mm, sheet_h_mm) / min(sheet_w_mm, sheet_h_mm)
    # Estimate camera tilt from perspective convergence of opposite edges
    persp_diff = max(
        abs(w_top - w_bot) / max(w_avg, 1.0),
        abs(h_left - h_right) / max(h_avg, 1.0),
    )
    tilt_deg = float(np.degrees(np.arcsin(np.clip(persp_diff * 1.15, 0.0, 0.85))))
    aspect_penalty = float(np.exp(-2.5 * abs(aspect_obs - aspect_exp)))
    final_conf = round(float(np.clip(conf * (0.65 + 0.35 * aspect_penalty), 0.1, 0.99)), 3)

    return PaperCalibration(
        corners_px=corners,
        width_mm=sheet_w_mm,
        height_mm=sheet_h_mm,
        px_per_mm=px_per_mm,
        rectified_rgb=rectified,
        homography_dst_to_src=H,
        aspect_observed=round(aspect_obs, 4),
        aspect_expected=round(aspect_exp, 4),
        confidence=final_conf,
        tilt_deg=round(tilt_deg, 1),
        mode=mode,
    )


def segment_key_shadow_free(
    rgb: np.ndarray, restrict_to_paper: bool = False, border_margin_px: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment a metallic key (brass, bronze, or nickel/silver) while rejecting soft paper shadows.

    Returns (key_filled_mask, keyring_hole_mask).
    """
    h, w, _ = rgb.shape
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    valid_region = np.ones((h, w), dtype=bool)
    if restrict_to_paper:
        chroma = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        p_score = B - 0.55 * chroma
        p_thresh = min(125.0, max(75.0, otsu_threshold(p_score)))
        pmask = p_score > p_thresh
        plab, pn = ndimage.label(pmask)
        if pn > 0:
            psizes = ndimage.sum(pmask, plab, range(1, pn + 1))
            paper = ndimage.binary_fill_holes(plab == (int(np.argmax(psizes)) + 1))
            if paper.mean() > 0.25:
                valid_region = ndimage.binary_erosion(paper, iterations=max(4, border_margin_px // 2))

    if border_margin_px > 0:
        valid_region[:border_margin_px, :] = False
        valid_region[-border_margin_px:, :] = False
        valid_region[:, :border_margin_px] = False
        valid_region[:, -border_margin_px:] = False

    lum = 0.299 * R + 0.587 * G + 0.114 * B
    roi_lum = lum[valid_region]
    bg_cut = np.percentile(roi_lum, 62)
    bg_pixels = rgb[valid_region & (lum >= bg_cut)]
    bg_rgb = np.median(bg_pixels, axis=0)
    bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-6

    bg_chrom = bg_rgb / (np.sum(bg_rgb) + 1e-6)
    pix_chrom = rgb / (np.sum(rgb, axis=2, keepdims=True) + 1e-6)
    # Chromaticity distance is invariant to neutral cast shadows on white paper!
    chrom_dist = np.linalg.norm(pix_chrom - bg_chrom, axis=2)
    rel_lum = lum / bg_lum

    # Check if key is chromatic (brass/gold/copper) vs neutral (nickel/silver/black)
    candidate_dark = valid_region & (rel_lum < 0.62)
    if np.any(candidate_dark) and float(np.percentile(chrom_dist[candidate_dark], 75)) > 0.065:
        # Brass/bronze key: rely strongly on chromaticity + deep occlusion threshold (<0.42)
        raw_mask = valid_region & ((chrom_dist > 0.052) | (rel_lum < 0.41))
    else:
        # Nickel/silver/dark key on white paper: use adaptive luminance + gradient interior
        raw_mask = valid_region & ((rel_lum < 0.56) | (chrom_dist > 0.060))

    raw_mask = ndimage.binary_opening(raw_mask, structure=np.ones((2, 2)))
    raw_mask = ndimage.binary_closing(raw_mask, structure=np.ones((3, 3)))

    labeled, n = ndimage.label(raw_mask)
    if n == 0:
        raise ValueError("Could not locate a key on the paper surface.")

    # Filter components to reasonable key sizes and pick largest
    sizes = ndimage.sum(raw_mask, labeled, range(1, n + 1))
    best_idx = int(np.argmax(sizes)) + 1
    key_outer = ndimage.binary_closing(labeled == best_idx, structure=np.ones((3, 3)))
    key_filled = ndimage.binary_fill_holes(key_outer)

    # Extract largest interior hole inside bow (keyring hole)
    holes = key_filled & (~key_outer)
    hlab, hn = ndimage.label(holes)
    hole_mask = np.zeros_like(key_filled)
    if hn > 0:
        hsizes = ndimage.sum(holes, hlab, range(1, hn + 1))
        hbest = int(np.argmax(hsizes)) + 1
        if hsizes[hbest - 1] >= 20:
            hole_mask = hlab == hbest

    return key_filled, hole_mask


def load_rgb_image(path_or_bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (str, bytes)) and isinstance(path_or_bytes, str):
        img = Image.open(path_or_bytes).convert("RGB")
    else:
        import io
        img = Image.open(io.BytesIO(path_or_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.float32)
