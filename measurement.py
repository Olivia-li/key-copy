"""Dual-photo metric co-registration, spine leveling, shoulder detection, and cut decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage

from key_specs import KEY_BLANKS, KeyBlankSpec, classify_key_blank
from perception import (
    PaperCalibration,
    calibrate_sheet,
    detect_optional_reference_card,
    segment_key_shadow_free,
)

np.seterr(all="ignore")


@dataclass
class KeyMeasurementResult:
    # Oriented canonical frame: Key horizontal, Bow on LEFT, Spine on TOP (y=0), Cuts facing DOWN (+y)
    aligned_rgb: np.ndarray
    aligned_mask: np.ndarray
    aligned_hole: np.ndarray
    px_per_mm: float
    source_used: str                  # 'coregistered_closeup' | 'rectified_sheet'
    cuts_originally_down: bool        # True if cuts faced downward when bow is on left (no mirror applied!)
    total_length_mm: float
    bow_height_mm: float
    shoulder_x_mm: float              # Distance from back of bow (x=0) to cylinder plug shoulder stop
    collar_x_mm: float                # Distance from back of bow to bow-collar transition
    blade_length_mm: float            # Shoulder stop to tip
    blade_height_mm: float            # Uncut height from spine
    spine_y_px: float
    shoulder_x_px: float
    tip_x_px: float
    # Sampled blade profile from shoulder (0.0 mm) to tip (blade_length_mm)
    profile_x_mm: np.ndarray
    remaining_height_mm: np.ndarray   # Remaining metal height from spine at each profile_x_mm
    # Full 2D key silhouette contour in canonical millimeter coordinates (x_mm, y_mm)
    outer_contour_mm: np.ndarray      # (N, 2)
    hole_contour_mm: Optional[np.ndarray]  # (M, 2) or None
    # Blank classification & decoded cuts
    detected_blank_code: str
    blank_rankings: List[Dict]
    pin_cuts: List[Dict]              # [{pin, x_mm, remaining_mm, snapped_code, snapped_remaining_mm, error_mm}]
    bitting_code: str
    calibration_info: Dict


def _orient_key_canonical(
    rgb: np.ndarray, key_mask: np.ndarray, hole_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Rotate (pure rigid 2D rotation, NO mirror reflection!) so bow is on LEFT, blade on RIGHT.

    Then level to 0.00 deg using the flat blade spine, and check whether cuts are on bottom or top.
    For our internal measurement coordinates we place Spine at TOP and Cuts at BOTTOM; if cuts were
    originally on TOP (obverse), we vertically flip ONLY the 2D profile query while recording
    `cuts_originally_down` so 3D obverse/reverse keyway milling handedness is never inverted!
    """
    ys, xs = np.where(key_mask)
    # Pre-crop around the key before rotating to avoid rotating huge blank paper regions
    pre_pad = 40
    py0 = max(0, int(ys.min()) - pre_pad)
    py1 = min(key_mask.shape[0], int(ys.max()) + pre_pad + 1)
    px0 = max(0, int(xs.min()) - pre_pad)
    px1 = min(key_mask.shape[1], int(xs.max()) + pre_pad + 1)
    rgb = rgb[py0:py1, px0:px1]
    key_mask = key_mask[py0:py1, px0:px1]
    hole_mask = hole_mask[py0:py1, px0:px1]

    ys, xs = np.where(key_mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    _, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    rough_angle = float(np.degrees(np.arctan2(major[1], major[0])))

    rot_rgb = ndimage.rotate(rgb, rough_angle, reshape=True, order=1, mode="nearest")
    rot_key = ndimage.rotate(key_mask.astype(np.float32), rough_angle, reshape=True, order=0) > 0.5
    rot_hole = ndimage.rotate(hole_mask.astype(np.float32), rough_angle, reshape=True, order=0) > 0.5

    ry, rx = np.where(rot_key)
    x0, x1 = int(rx.min()), int(rx.max())
    mid = (x0 + x1) // 2
    # Bow half has much larger area/height than narrow blade half; rotate 180 deg (pure rotation!) if bow is on right
    if rot_key[:, mid:x1].sum() > rot_key[:, x0:mid].sum():
        rot_rgb = rot_rgb[::-1, ::-1, :]
        rot_key = rot_key[::-1, ::-1]
        rot_hole = rot_hole[::-1, ::-1]
        ry, rx = np.where(rot_key)
        x0, x1 = int(rx.min()), int(rx.max())

    # Precision spine-line leveling on the middle of the blade [58% .. 88% of total key length]
    bx = np.arange(int(x0 + 0.58 * (x1 - x0)), int(x0 + 0.88 * (x1 - x0)))
    top_edge = []
    bot_edge = []
    valid_bx = []
    for x in bx:
        col = np.where(rot_key[:, x])[0]
        if len(col) > 4:
            valid_bx.append(x)
            top_edge.append(float(col.min()))
            bot_edge.append(float(col.max()))
    valid_bx_arr = np.asarray(valid_bx, dtype=np.float64)
    top_arr = np.asarray(top_edge, dtype=np.float64)
    bot_arr = np.asarray(bot_edge, dtype=np.float64)

    s_top, i_top = np.polyfit(valid_bx_arr, top_arr, 1)
    s_bot, i_bot = np.polyfit(valid_bx_arr, bot_arr, 1)
    std_top = float(np.std(top_arr - (s_top * valid_bx_arr + i_top)))
    std_bot = float(np.std(bot_arr - (s_bot * valid_bx_arr + i_bot)))

    # Whichever edge has smaller residual std is the straight uncut SPINE!
    spine_on_top = std_top <= std_bot
    fine_slope = s_top if spine_on_top else s_bot
    fine_angle = float(np.degrees(np.arctan(fine_slope)))

    if abs(fine_angle) > 0.03:
        rot_rgb = ndimage.rotate(rot_rgb, fine_angle, reshape=False, order=1, mode="nearest")
        rot_key = ndimage.rotate(rot_key.astype(np.float32), fine_angle, reshape=False, order=1) > 0.5
        rot_hole = ndimage.rotate(rot_hole.astype(np.float32), fine_angle, reshape=False, order=1) > 0.5

    cuts_originally_down = bool(spine_on_top)
    if not spine_on_top:
        # Flip vertically into canonical analysis coords (Bow=LEFT, Spine=TOP, Cuts=BOTTOM)
        rot_rgb = rot_rgb[::-1, :, :]
        rot_key = rot_key[::-1, :]
        rot_hole = rot_hole[::-1, :]

    # Tight crop with clean padding
    cy, cx = np.where(rot_key)
    pad = 24
    y_min = max(0, int(cy.min()) - pad)
    y_max = min(rot_key.shape[0], int(cy.max()) + pad + 1)
    x_min = max(0, int(cx.min()) - pad)
    x_max = min(rot_key.shape[1], int(cx.max()) + pad + 1)

    return (
        rot_rgb[y_min:y_max, x_min:x_max],
        rot_key[y_min:y_max, x_min:x_max],
        rot_hole[y_min:y_max, x_min:x_max],
        cuts_originally_down,
    )


def _extract_contour_mm(
    binary_mask: np.ndarray, origin_x_px: float, origin_y_px: float, px_per_mm: float
) -> Optional[np.ndarray]:
    """Extract ordered closed polygon contour in millimeter coordinates using contourpy."""
    import contourpy

    if not np.any(binary_mask):
        return None
    padded = np.pad(binary_mask.astype(np.float32), 2, mode="constant", constant_values=0.0)
    # Slight Gaussian smoothing gives clean sub-pixel marching-squares boundary without stair-stepping
    smooth = ndimage.gaussian_filter(padded, sigma=0.65)
    cg = contourpy.contour_generator(z=smooth)
    lines = cg.lines(0.5)
    if not lines:
        return None
    longest = max(lines, key=lambda arr: len(arr))
    # Remove 2-pixel padding offset
    pts_px = longest - 2.0
    pts_mm = np.column_stack(
        [
            (pts_px[:, 0] - origin_x_px) / px_per_mm,
            (pts_px[:, 1] - origin_y_px) / px_per_mm,
        ]
    )
    return pts_mm


def _locate_shoulder_and_spine(
    key_mask: np.ndarray, px_per_mm: float
) -> Tuple[float, float, float, float, float]:
    """Locate x0_px, tip_x_px, collar_x_px, shoulder_x_px (plug datum), and spine_y_px."""
    ys, xs = np.where(key_mask)
    x0_px = float(xs.min())
    tip_x_px = float(xs.max())
    total_w = tip_x_px - x0_px

    # Spine y is median top edge across the flat blade region [60% .. 88%]
    blade_xs = np.arange(int(x0_px + 0.60 * total_w), int(x0_px + 0.88 * total_w))
    spine_samples = [np.where(key_mask[:, x])[0].min() for x in blade_xs if np.any(key_mask[:, x])]
    spine_y_px = float(np.median(spine_samples))

    # Measure top, bottom, and total height along x from 25% to 68% of key length
    scan_start = int(x0_px + 0.25 * total_w)
    scan_end = int(x0_px + 0.68 * total_w)
    scan_xs = np.arange(scan_start, scan_end)
    heights_mm = np.zeros(len(scan_xs), dtype=np.float64)
    tops_px = np.zeros(len(scan_xs), dtype=np.float64)
    bots_px = np.zeros(len(scan_xs), dtype=np.float64)
    for i, x in enumerate(scan_xs):
        col = np.where(key_mask[:, x])[0]
        if len(col) > 0:
            tops_px[i] = float(col.min())
            bots_px[i] = float(col.max())
            heights_mm[i] = (bots_px[i] - tops_px[i]) / px_per_mm

    # Estimate nominal uncut blade height from just past the shoulder [56% .. 64%]
    ref_xs = np.arange(int(x0_px + 0.53 * total_w), int(x0_px + 0.60 * total_w))
    ref_hs = [
        (np.where(key_mask[:, x])[0].max() - spine_y_px) / px_per_mm
        for x in ref_xs
        if np.any(key_mask[:, x])
    ]
    blade_h_est = float(np.percentile(ref_hs, 85)) if ref_hs else 8.6

    # Collar transition: where bow height (>18 mm) drops below ~16 mm
    collar_indices = np.where(heights_mm < 16.5)[0]
    collar_x_px = float(scan_xs[collar_indices[0]]) if len(collar_indices) > 0 else x0_px + 0.42 * total_w

    # Plug-stop shoulder datum:
    # Look for the crisp drop from shoulder/collar (height > blade_h_est + 1.1 mm) to blade!
    # Crucially, check where the BOTTOM shoulder step begins (cylinder plug face on pin side)
    # vs top shoulder step so ramped top shoulders (like SC1) don't shift pin centers by 1mm!
    above_blade = np.where(heights_mm > blade_h_est + 1.15)[0]
    if len(above_blade) > 0:
        last_thick_idx = int(above_blade[-1])
        # Check steepest negative derivative in bots_px (bottom shoulder cliff) near last_thick_idx
        win_lo = max(1, last_thick_idx - int(round(2.0 * px_per_mm)))
        win_hi = min(len(scan_xs) - 1, last_thick_idx + int(round(0.8 * px_per_mm)))
        bot_grad = -np.gradient(bots_px[win_lo : win_hi + 1])
        if len(bot_grad) > 0 and np.max(bot_grad) > 0.35:
            shoulder_idx = win_lo + int(np.argmax(bot_grad))
        else:
            shoulder_idx = last_thick_idx
        shoulder_x_px = float(scan_xs[shoulder_idx])
    else:
        shoulder_x_px = collar_x_px

    return x0_px, tip_x_px, collar_x_px, shoulder_x_px, spine_y_px


def decode_cuts_for_blank(
    spec: KeyBlankSpec, profile_x_mm: np.ndarray, remaining_height_mm: np.ndarray
) -> Tuple[List[Dict], str]:
    """Decode per-pin millimeter cuts and snapped factory bitting codes for a given blank spec."""
    pin_cuts = []
    codes = []
    for idx, pin_x in enumerate(spec.pin_positions_mm(), start=1):
        if len(profile_x_mm) > 2:
            # Sample small 0.5mm flat window around pin center
            mask = np.abs(profile_x_mm - pin_x) <= 0.28
            if np.any(mask):
                rem_mm = float(np.percentile(remaining_height_mm[mask], 25))
            else:
                rem_mm = float(np.interp(pin_x, profile_x_mm, remaining_height_mm))
        else:
            rem_mm = spec.root_depth_0_mm
        code, err_mm = spec.remaining_mm_to_code(rem_mm)
        snapped_rem = spec.code_to_remaining_mm(code)
        codes.append(str(code))
        pin_cuts.append(
            {
                "pin": idx,
                "x_mm": round(pin_x, 2),
                "remaining_mm": round(rem_mm, 2),
                "cut_depth_mm": round(max(0.0, spec.blade_height_mm - rem_mm), 2),
                "snapped_code": int(code),
                "snapped_remaining_mm": round(snapped_rem, 2),
                "error_mm": round(err_mm, 2),
            }
        )
    return pin_cuts, "".join(codes)


def analyze_key_images(
    sheet_rgb: np.ndarray,
    closeup_rgb: Optional[np.ndarray] = None,
    custom_corners_px: Optional[List[List[float]]] = None,
    override_blank_code: Optional[str] = None,
    paper_width_in: float = 11.0,
    paper_height_in: float = 8.5,
) -> KeyMeasurementResult:
    """Full end-to-end calibration, co-registration, blank detection, and bitting measurement."""
    cal: PaperCalibration = calibrate_sheet(
        sheet_rgb,
        custom_corners_px=custom_corners_px,
        paper_width_in=paper_width_in,
        paper_height_in=paper_height_in,
        px_per_mm=7.5,
    )

    sheet_key_raw, sheet_hole_raw = segment_key_shadow_free(
        cal.rectified_rgb, restrict_to_paper=False, border_margin_px=18
    )
    card_found, card_ratio = detect_optional_reference_card(
        cal.rectified_rgb, cal.px_per_mm, sheet_key_raw
    )
    cal.card_detected = card_found
    cal.card_scale_agreement = card_ratio

    # Orient sheet key to measure ground-truth metric dimensions
    s_rgb, s_mask, s_hole, s_cuts_down = _orient_key_canonical(
        cal.rectified_rgb, sheet_key_raw, sheet_hole_raw
    )
    sy, sx = np.where(s_mask)
    sheet_total_len_mm = float(sx.max() - sx.min()) / cal.px_per_mm
    sheet_bow_h_mm = float(sy.max() - sy.min()) / cal.px_per_mm

    # Parallax height correction (~1.0 mm half-thickness of brass blade above paper surface)
    if cal.tilt_deg > 3.0:
        parallax_factor = 1.0 - 0.0018 * np.tan(np.radians(cal.tilt_deg))
        sheet_total_len_mm *= float(np.clip(parallax_factor, 0.985, 1.0))

    # If a high-resolution closeup image is provided, segment & co-register its scale to sheet!
    source_used = "rectified_sheet"
    use_rgb, use_mask, use_hole, cuts_down = s_rgb, s_mask, s_hole, s_cuts_down
    px_per_mm = cal.px_per_mm

    if closeup_rgb is not None:
        try:
            c_key_raw, c_hole_raw = segment_key_shadow_free(
                closeup_rgb, restrict_to_paper=True, border_margin_px=12
            )
            c_rgb, c_mask, c_hole, c_cuts_down = _orient_key_canonical(
                closeup_rgb, c_key_raw, c_hole_raw
            )
            cy, cx = np.where(c_mask)
            c_len_px = float(cx.max() - cx.min())
            c_bow_px = float(cy.max() - cy.min())
            if c_len_px > 120:
                scale_len = c_len_px / max(sheet_total_len_mm, 10.0)
                scale_bow = c_bow_px / max(sheet_bow_h_mm, 8.0)
                # Blend length & bow height scales if closely consistent (verifies rigid match!)
                if abs(scale_len - scale_bow) / max(scale_len, 1e-6) < 0.08:
                    c_px_per_mm = 0.75 * scale_len + 0.25 * scale_bow
                else:
                    c_px_per_mm = scale_len
                if c_px_per_mm >= cal.px_per_mm * 0.85:
                    use_rgb, use_mask, use_hole, cuts_down = c_rgb, c_mask, c_hole, c_cuts_down
                    px_per_mm = float(c_px_per_mm)
                    source_used = "coregistered_closeup"
        except Exception:
            # Fall back seamlessly to rectified sheet if closeup segmentation fails
            pass

    x0_px, tip_x_px, collar_x_px, shoulder_x_px, spine_y_px = _locate_shoulder_and_spine(
        use_mask, px_per_mm
    )
    uy, ux = np.where(use_mask)
    total_length_mm = float(tip_x_px - x0_px) / px_per_mm
    bow_height_mm = float(uy.max() - uy.min()) / px_per_mm
    shoulder_x_mm = float(shoulder_x_px - x0_px) / px_per_mm
    collar_x_mm = float(collar_x_px - x0_px) / px_per_mm
    blade_length_mm = float(tip_x_px - shoulder_x_px) / px_per_mm

    # Extract sub-pixel outer & hole contours in canonical mm (origin at (x0_px, spine_y_px))
    outer_contour_mm = _extract_contour_mm(use_mask, x0_px, spine_y_px, px_per_mm)
    hole_contour_mm = _extract_contour_mm(use_hole, x0_px, spine_y_px, px_per_mm)

    # Extract dense sub-pixel blade profile from shoulder (0.0 mm) to tip (blade_length_mm)
    # Using outer_contour_mm bottom edge gives true sub-pixel cut heights!
    sample_x_mm = np.linspace(0.0, blade_length_mm, max(80, int(round(blade_length_mm / 0.12))))
    remaining_mm = np.zeros_like(sample_x_mm)
    for i, dx_mm in enumerate(sample_x_mm):
        x_px = int(round(shoulder_x_px + dx_mm * px_per_mm))
        x_px = int(np.clip(x_px, 0, use_mask.shape[1] - 1))
        col = np.where(use_mask[:, x_px])[0]
        if len(col) > 0:
            remaining_mm[i] = max(0.2, float(col.max() - spine_y_px) / px_per_mm)
        elif i > 0:
            remaining_mm[i] = remaining_mm[i - 1]

    # Refine remaining_mm with sub-pixel contour points along the cut edge where available
    if outer_contour_mm is not None and len(outer_contour_mm) > 30:
        blade_pts = outer_contour_mm[
            (outer_contour_mm[:, 0] >= shoulder_x_mm)
            & (outer_contour_mm[:, 0] <= shoulder_x_mm + blade_length_mm)
            & (outer_contour_mm[:, 1] > 2.2)
        ]
        if len(blade_pts) > 20:
            order = np.argsort(blade_pts[:, 0])
            bx_rel = blade_pts[order, 0] - shoulder_x_mm
            by_rem = blade_pts[order, 1]
            # Bin in 0.15mm intervals taking max y (outermost cut edge)
            for i, dx_mm in enumerate(sample_x_mm):
                near = by_rem[np.abs(bx_rel - dx_mm) <= 0.18]
                if len(near) > 0:
                    remaining_mm[i] = float(np.max(near))

    # Light Savitzky-like smoothing (sigma=0.15 mm) to remove pixel staircase without dulling valleys
    remaining_mm = ndimage.gaussian_filter1d(remaining_mm, sigma=1.1)

    # Uncut blade height right after shoulder [0.8 .. 2.2 mm]
    uncut_slice = remaining_mm[(sample_x_mm >= 0.8) & (sample_x_mm <= 2.4)]
    blade_height_mm = float(np.percentile(uncut_slice, 90)) if len(uncut_slice) > 0 else 8.60

    # Extract cross-section luminance profile across blade for groove classification
    g_x0 = int(round(shoulder_x_px + 2.0 * px_per_mm))
    g_x1 = int(round(shoulder_x_px + min(11.0, blade_length_mm * 0.45) * px_per_mm))
    g_y0 = int(round(spine_y_px))
    g_y1 = min(use_rgb.shape[0], int(round(spine_y_px + blade_height_mm * px_per_mm)))
    groove_prof = None
    groove_y_mm = None
    if g_x1 > g_x0 + 5 and g_y1 > g_y0 + 8:
        patch = use_rgb[g_y0:g_y1, g_x0:g_x1]
        patch_lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        groove_prof = np.mean(patch_lum, axis=1)
        groove_y_mm = np.arange(len(groove_prof), dtype=np.float64) / px_per_mm

    rankings = classify_key_blank(
        blade_length_mm=blade_length_mm,
        blade_height_mm=blade_height_mm,
        x_profile_mm=sample_x_mm,
        remaining_profile_mm=remaining_mm,
        groove_profile_norm=groove_prof,
        groove_y_mm=groove_y_mm,
        cuts_originally_down=cuts_down,
    )

    if override_blank_code and override_blank_code in KEY_BLANKS:
        chosen_code = override_blank_code
    else:
        chosen_code = rankings[0]["code"] if rankings else "SC1"

    chosen_spec = KEY_BLANKS[chosen_code]
    pin_cuts, bitting_code = decode_cuts_for_blank(chosen_spec, sample_x_mm, remaining_mm)

    cal_info = {
        "corners_px": cal.corners_px.round(2).tolist(),
        "paper_width_mm": round(cal.width_mm, 2),
        "paper_height_mm": round(cal.height_mm, 2),
        "sheet_px_per_mm": round(cal.px_per_mm, 3),
        "effective_px_per_mm": round(px_per_mm, 3),
        "aspect_observed": cal.aspect_observed,
        "aspect_expected": cal.aspect_expected,
        "confidence": cal.confidence,
        "tilt_deg": cal.tilt_deg,
        "mode": cal.mode,
        "card_detected": cal.card_detected,
        "card_scale_agreement": cal.card_scale_agreement,
        "source_used": source_used,
    }

    return KeyMeasurementResult(
        aligned_rgb=use_rgb,
        aligned_mask=use_mask,
        aligned_hole=use_hole,
        px_per_mm=px_per_mm,
        source_used=source_used,
        cuts_originally_down=cuts_down,
        total_length_mm=round(total_length_mm, 2),
        bow_height_mm=round(bow_height_mm, 2),
        shoulder_x_mm=round(shoulder_x_mm, 2),
        collar_x_mm=round(collar_x_mm, 2),
        blade_length_mm=round(blade_length_mm, 2),
        blade_height_mm=round(blade_height_mm, 2),
        spine_y_px=spine_y_px,
        shoulder_x_px=shoulder_x_px,
        tip_x_px=tip_x_px,
        profile_x_mm=sample_x_mm,
        remaining_height_mm=remaining_mm,
        outer_contour_mm=outer_contour_mm,
        hole_contour_mm=hole_contour_mm,
        detected_blank_code=chosen_code,
        blank_rankings=rankings,
        pin_cuts=pin_cuts,
        bitting_code=bitting_code,
        calibration_info=cal_info,
    )
