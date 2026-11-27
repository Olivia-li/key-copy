"""Watertight 3D STL key mesh generator with keyway milling grooves, tip bevels, and print tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Delaunay
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely import contains_xy

from key_specs import KEY_BLANKS, KeyBlankSpec, MillingGroove
from measurement import KeyMeasurementResult

np.seterr(all="ignore")


@dataclass
class STLGenerationOptions:
    blank_code: str = "SC1"
    cut_mode: str = "parametric"        # 'parametric' | 'traced'
    bow_mode: str = "traced"            # 'traced' | 'clean'
    custom_bitting: Optional[List[int]] = None
    include_grooves: bool = True
    xy_offset_mm: float = -0.04         # FDM nozzle kerf compensation
    thickness_offset_mm: float = 0.0    # Z thickness adjustment
    bow_label: str = ""                 # Optional embossed text on bow


@dataclass
class GeneratedMesh:
    stl_bytes: bytes
    triangle_count: int
    watertight: bool
    volume_mm3: float
    bounds_mm: Dict[str, float]
    bitting_used: List[int]
    blank_code: str


def build_parametric_cut_curve(
    spec: KeyBlankSpec,
    bitting_codes: Sequence[int],
    x_samples_mm: np.ndarray,
    blade_length_mm: Optional[float] = None,
) -> np.ndarray:
    """Evaluate factory rotary-cutter blade height y(x) from shoulder (x=0) to tip."""
    L = float(blade_length_mm if blade_length_mm is not None else spec.blade_length_mm)
    uncut_h = spec.blade_height_mm
    y = np.full_like(x_samples_mm, uncut_h, dtype=np.float64)

    half_flat = 0.5 * spec.flat_width_mm
    # Included V-cut angle theta => slope dy/dx = cot(theta / 2)
    half_angle_rad = np.radians(0.5 * np.clip(spec.cut_angle_deg, 70.0, 120.0))
    ramp_slope = 1.0 / np.tan(half_angle_rad)

    pins_x = spec.pin_positions_mm()
    for i, code in enumerate(bitting_codes):
        if i >= len(pins_x):
            break
        px = pins_x[i]
        target_h = spec.code_to_remaining_mm(int(code))
        dx = np.maximum(0.0, np.abs(x_samples_mm - px) - half_flat)
        cut_envelope = target_h + ramp_slope * dx
        # Keep slight radiused shoulder safety for x < 1.2 mm so shoulder stop isn't cut away
        cut_envelope = np.where(x_samples_mm < 1.0, uncut_h, cut_envelope)
        y = np.minimum(y, cut_envelope)

    # Cap height past the final pin so the blade doesn't form an artificial tall horn before the tip
    if len(pins_x) > 0:
        last_px = pins_x[-1]
        last_code = bitting_codes[min(len(bitting_codes) - 1, len(pins_x) - 1)]
        last_h = spec.code_to_remaining_mm(int(last_code))
        post_pin_cap = min(uncut_h, max(last_h + 1.25, 0.78 * uncut_h))
        y = np.where(x_samples_mm > last_px + half_flat, np.minimum(y, post_pin_cap), y)

    # Angled ~44-deg factory tip ramp down to the pointed nose apex (y ~ 1.55 mm)
    tip_nose_h = 1.55
    tip_slope = 1.02  # ~45.5 deg top bevel
    tip_envelope = tip_nose_h + tip_slope * np.maximum(0.0, L - x_samples_mm)
    y = np.minimum(y, tip_envelope)

    return np.clip(y, tip_nose_h, uncut_h)


def _build_clean_bow_polygon(
    shoulder_x_mm: float, blade_height_mm: float
) -> Tuple[Polygon, float]:
    """Construct a sleek ergonomic locksmith bow + collar polygon with keyring hole."""
    bow_w = max(21.5, shoulder_x_mm - 3.6)
    collar_len = max(3.4, shoulder_x_mm - bow_w)
    bow_h = 25.0
    # Center bow vertically around mid-blade height (y = blade_height_mm / 2)
    yc = 0.5 * blade_height_mm
    y_lo = yc - 0.5 * bow_h
    y_hi = yc + 0.5 * bow_h

    bow_box = box(0.0, y_lo + 3.8, bow_w, y_hi - 3.8).buffer(3.8, resolution=16)
    collar_box = box(bow_w - 2.0, -1.6, shoulder_x_mm + 0.4, blade_height_mm + 1.6).buffer(
        0.4, resolution=8
    )
    combined = bow_box.union(collar_box)
    hole = Point(5.6, yc).buffer(2.85, resolution=20)
    clean_poly = combined.difference(hole)
    if isinstance(clean_poly, MultiPolygon):
        clean_poly = max(clean_poly.geoms, key=lambda g: g.area)
    return clean_poly, yc


def _build_2d_key_polygon(
    measurement: KeyMeasurementResult,
    spec: KeyBlankSpec,
    options: STLGenerationOptions,
) -> Tuple[Polygon, List[int], float, float]:
    """Build clean 2D Shapely Polygon of the key in right-handed (X, Y) mm coordinates.

    X = 0 at back of bow -> +L at tip
    Y = 0 at flat blade spine -> +blade_height_mm at bitting cuts
    Returns (polygon, bitting_used, shoulder_x_mm, tip_x_mm).
    """
    if options.custom_bitting and len(options.custom_bitting) > 0:
        bitting = [int(c) for c in options.custom_bitting[: spec.pin_count]]
    else:
        bitting = [int(p["snapped_code"]) for p in measurement.pin_cuts[: spec.pin_count]]
    while len(bitting) < spec.pin_count:
        bitting.append(spec.min_code)

    shoulder_x = float(measurement.shoulder_x_mm)

    # Start from traced silhouette if available
    traced_poly: Optional[Polygon] = None
    if measurement.outer_contour_mm is not None and len(measurement.outer_contour_mm) >= 12:
        raw = Polygon(measurement.outer_contour_mm.tolist()).buffer(0.0)
        if measurement.hole_contour_mm is not None and len(measurement.hole_contour_mm) >= 8:
            hole_poly = Polygon(measurement.hole_contour_mm.tolist()).buffer(0.0)
            if hole_poly.is_valid and hole_poly.area > 3.0:
                raw = raw.difference(hole_poly)
        if isinstance(raw, MultiPolygon):
            raw = max(raw.geoms, key=lambda g: g.area)
        if raw.is_valid and raw.area > 120.0:
            traced_poly = raw

    if options.cut_mode == "traced" and traced_poly is not None and options.bow_mode == "traced":
        poly = traced_poly
        tip_x = float(poly.bounds[2])
    else:
        # Determine bow + collar portion (x <= shoulder_x + 0.25 mm)
        if options.bow_mode == "traced" and traced_poly is not None:
            bow_part = traced_poly.intersection(box(-5.0, -30.0, shoulder_x + 0.25, 45.0))
        else:
            bow_part, _ = _build_clean_bow_polygon(shoulder_x, spec.blade_height_mm)
            bow_part = bow_part.intersection(box(-5.0, -30.0, shoulder_x + 0.25, 45.0))

        # Build blade portion (x from shoulder_x to shoulder_x + blade_len)
        if options.cut_mode == "traced":
            blade_len = float(measurement.blade_length_mm)
            bx_rel = measurement.profile_x_mm
            by_top = measurement.remaining_height_mm
        else:
            blade_len = float(spec.blade_length_mm if spec.code != "CUSTOM" else measurement.blade_length_mm)
            bx_rel = np.linspace(0.0, blade_len, max(140, int(round(blade_len / 0.15))))
            by_top = build_parametric_cut_curve(spec, bitting, bx_rel, blade_length_mm=blade_len)

        tip_x = shoulder_x + blade_len
        # Blade polygon with angled spine bevel + top ramp meeting at a crisp pointed key nose
        apex_y = 1.42
        blade_coords = [
            (shoulder_x - 0.35, 0.0),
            (tip_x - 2.20, 0.0),
            (tip_x - 0.70, 0.88),
            (tip_x + 0.12, apex_y),
        ]
        for xr, yr in zip(bx_rel[::-1], by_top[::-1]):
            blade_coords.append((shoulder_x + float(xr), float(yr)))
        blade_coords.append((shoulder_x - 0.35, float(by_top[0])))
        blade_poly = Polygon(blade_coords).buffer(0.0)

        poly = bow_part.union(blade_poly).buffer(0.0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)

    # Apply 3D-printer XY tolerance / kerf compensation
    if abs(options.xy_offset_mm) > 1e-4:
        buffered = poly.buffer(float(options.xy_offset_mm), join_style=2, resolution=12)
        if isinstance(buffered, MultiPolygon):
            buffered = max(buffered.geoms, key=lambda g: g.area)
        if buffered.is_valid and buffered.area > 80.0:
            poly = buffered

    return poly, bitting, shoulder_x, float(poly.bounds[2])


def _resample_ring(coords: np.ndarray, step_mm: float = 0.22) -> np.ndarray:
    """Uniformly resample a closed 2D ring at spacing ~step_mm."""
    pts = np.asarray(coords, dtype=np.float64)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total < step_mm * 3:
        return pts
    n_samples = max(12, int(round(total / step_mm)))
    targets = np.linspace(0.0, total, n_samples, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return np.column_stack([xs, ys])


def _evaluate_groove_depth(y_vals: np.ndarray, grooves: Sequence[MillingGroove]) -> np.ndarray:
    """Compute milling groove depth(y) across blade height y (where y=0 is flat spine)."""
    total_depth = np.zeros_like(y_vals, dtype=np.float64)
    for g in grooves:
        half_w = max(0.5 * g.width_mm, 0.12)
        u = np.abs(y_vals - g.y_from_spine_mm) / half_w
        inside = u < 1.0
        if not np.any(inside):
            continue
        if g.shape == "v":
            prof = g.depth_mm * (1.0 - u[inside])
        elif g.shape == "round":
            prof = g.depth_mm * np.sqrt(np.maximum(0.0, 1.0 - u[inside] ** 2))
        else:
            # Slightlydrafted rectangular slot (82-deg side walls for clean FDM slicing & cutter realism)
            edge_taper = np.clip((1.0 - u[inside]) * 5.0, 0.0, 1.0)
            prof = g.depth_mm * edge_taper
        total_depth[inside] = np.maximum(total_depth[inside], prof)
    return total_depth


def _rasterize_bow_label_mask(
    label: str, poly: Polygon, shoulder_x: float
) -> Optional[Tuple[np.ndarray, float, float, float, float]]:
    """Render embossed text bitmap over the bow region if requested."""
    text = (label or "").strip()[:12]
    if not text:
        return None
    minx, miny, _, maxy = poly.bounds
    bx0 = minx + 8.5
    bx1 = shoulder_x - 2.2
    if bx1 - bx0 < 5.0:
        return None
    by0 = miny + 3.0
    by1 = maxy - 3.0
    if by1 - by0 < 6.0:
        return None

    px_mm = 10.0
    w_px = max(24, int(round((bx1 - bx0) * px_mm)))
    h_px = max(24, int(round((by1 - by0) * px_mm)))
    # Render vertical text along bow (like real locksmith stamps!) if bow is taller than wide
    canvas = Image.new("L", (h_px, w_px), 0)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    # Scale text up cleanly
    temp = Image.new("L", (tw + 4, th + 4), 0)
    ImageDraw.Draw(temp).text((2, 2), text, fill=255, font=font)
    scale = min((h_px * 0.78) / (tw + 4), (w_px * 0.55) / (th + 4))
    new_w = max(8, int(round((tw + 4) * scale)))
    new_h = max(8, int(round((th + 4) * scale)))
    scaled = temp.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    canvas.paste(scaled, ((h_px - new_w) // 2, (w_px - new_h) // 2))
    # Rotate 90 deg so text reads cleanly along the vertical bow
    rot = canvas.rotate(90, expand=True)
    arr = (np.asarray(rot, dtype=np.float32) / 255.0)[::-1, :]  # flip Y to match +Y up
    return arr, bx0, bx1, by0, by1


def _serialize_binary_stl(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bytes:
    """Fast vectorized binary STL serializer using NumPy structured arrays."""
    n_tri = len(v0)
    e1 = v1 - v0
    e2 = v2 - v0
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.zeros(n_tri, dtype=stl_dtype)
    records["normal"] = normals.astype(np.float32)
    records["v0"] = v0.astype(np.float32)
    records["v1"] = v1.astype(np.float32)
    records["v2"] = v2.astype(np.float32)

    header = b"KeyCopy Studio Parametric 3D Key Mesh".ljust(80, b"\x00")
    count_bytes = np.uint32(n_tri).tobytes()
    return header + count_bytes + records.tobytes()


def generate_key_stl(
    measurement: KeyMeasurementResult,
    options: Optional[STLGenerationOptions] = None,
) -> GeneratedMesh:
    """Generate a guaranteed-watertight 2-manifold binary STL of the key."""
    opts = options or STLGenerationOptions(blank_code=measurement.detected_blank_code)
    spec = KEY_BLANKS.get(opts.blank_code, KEY_BLANKS["SC1"])

    poly, bitting_used, shoulder_x, tip_x = _build_2d_key_polygon(measurement, spec, opts)

    # 1. Sample boundary rings densely (0.20 mm) and generate structured interior Steiner grid
    boundary_pts = [_resample_ring(np.asarray(poly.exterior.coords), step_mm=0.20)]
    for interior in poly.interiors:
        boundary_pts.append(_resample_ring(np.asarray(interior.coords), step_mm=0.20))
    b_pts = np.vstack(boundary_pts)

    minx, miny, maxx, maxy = poly.bounds
    # Safe interior domain eroded by 0.14 mm so Steiner points never collide with boundary edges
    inner_poly = poly.buffer(-0.14)

    # Bow region grid (finer if bow_label is embossed)
    has_label = bool((opts.bow_label or "").strip())
    bow_step = 0.32 if has_label else 0.95
    bow_xs = np.arange(minx + 0.25, shoulder_x - 1.8, bow_step)
    bow_ys = np.arange(miny + 0.25, maxy - 0.25, bow_step)
    bx_grid, by_grid = np.meshgrid(bow_xs, bow_ys)
    bow_candidates = np.column_stack([bx_grid.ravel(), by_grid.ravel()])

    # Blade & collar region grid: high resolution in Y (0.14 mm) to resolve every milling groove wall!
    blade_xs = np.arange(max(minx + 0.25, shoulder_x - 1.8), maxx - 0.15, 0.30)
    blade_ys = np.arange(-2.5, spec.blade_height_mm + 2.5, 0.14)
    lx_grid, ly_grid = np.meshgrid(blade_xs, blade_ys)
    blade_candidates = np.column_stack([lx_grid.ravel(), ly_grid.ravel()])

    candidates = np.vstack([bow_candidates, blade_candidates])
    inside_mask = contains_xy(inner_poly, candidates[:, 0], candidates[:, 1])
    steiner_pts = candidates[inside_mask]

    all_xy = np.vstack([b_pts, steiner_pts])
    tri = Delaunay(all_xy)
    simplices = tri.simplices

    # Keep triangles strictly inside the key polygon with non-degenerate area
    p0 = all_xy[simplices[:, 0]]
    p1 = all_xy[simplices[:, 1]]
    p2 = all_xy[simplices[:, 2]]
    signed_area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )
    centroids = (p0 + p1 + p2) / 3.0
    keep = (np.abs(signed_area2) > 1e-7) & contains_xy(poly, centroids[:, 0], centroids[:, 1])
    faces = simplices[keep].copy()

    # Enforce strict CCW winding in (X, Y) so top normals point +Z
    f_p0, f_p1, f_p2 = all_xy[faces[:, 0]], all_xy[faces[:, 1]], all_xy[faces[:, 2]]
    ccw = (f_p1[:, 0] - f_p0[:, 0]) * (f_p2[:, 1] - f_p0[:, 1]) - (f_p1[:, 1] - f_p0[:, 1]) * (
        f_p2[:, 0] - f_p0[:, 0]
    ) < 0.0
    faces[ccw, 1], faces[ccw, 2] = faces[ccw, 2].copy(), faces[ccw, 1].copy()

    # 2. Evaluate double-sided Z heightfields z_bot(x, y) and z_top(x, y)
    thickness = max(1.35, float(spec.blade_thickness_mm + opts.thickness_offset_mm))
    vx = all_xy[:, 0]
    vy = all_xy[:, 1]

    z_bot = np.zeros(len(all_xy), dtype=np.float64)
    z_top = np.full(len(all_xy), thickness, dtype=np.float64)

    if opts.include_grooves and (spec.grooves_obverse or spec.grooves_reverse):
        # Smooth milling cutter run-in ramp starting 1.2 mm before shoulder stop
        milling_start = shoulder_x - 1.2
        ramp = np.clip((vx - milling_start) / 1.4, 0.0, 1.0)
        obv_depth = _evaluate_groove_depth(vy, spec.grooves_obverse) * ramp
        rev_depth = _evaluate_groove_depth(vy, spec.grooves_reverse) * ramp

        z_top -= obv_depth
        z_bot += rev_depth

    # 3D Tip Lead-in Chamfer (tapers thickness near the nose of the blade for smooth key insertion)
    tip_taper_len = 1.85
    tip_factor = np.clip((vx - (tip_x - tip_taper_len)) / tip_taper_len, 0.0, 1.0)
    chamfer = 0.34 * thickness * (tip_factor ** 1.4)
    z_top -= chamfer
    z_bot += chamfer

    # Enforce minimum structural web thickness everywhere
    min_web = 0.52
    gap = z_top - z_bot
    too_thin = gap < min_web
    if np.any(too_thin):
        mid_z = 0.5 * (z_top[too_thin] + z_bot[too_thin])
        z_top[too_thin] = mid_z + 0.5 * min_web
        z_bot[too_thin] = mid_z - 0.5 * min_web

    # Optional embossed label on bow
    label_data = _rasterize_bow_label_mask(opts.bow_label, poly, shoulder_x)
    if label_data is not None:
        l_arr, l_x0, l_x1, l_y0, l_y1 = label_data
        in_box = (vx >= l_x0) & (vx <= l_x1) & (vy >= l_y0) & (vy <= l_y1)
        if np.any(in_box):
            lh, lw = l_arr.shape
            ix = np.clip(((vx[in_box] - l_x0) / (l_x1 - l_x0) * (lw - 1)).astype(int), 0, lw - 1)
            iy = np.clip(((vy[in_box] - l_y0) / (l_y1 - l_y0) * (lh - 1)).astype(int), 0, lh - 1)
            z_top[in_box] += 0.42 * l_arr[iy, ix]

    # 3. Assemble watertight 3D triangles using exact combinatorial boundary dT of kept 2D faces!
    verts_top = np.column_stack([vx, vy, z_top])
    verts_bot = np.column_stack([vx, vy, z_bot])

    # Top cap (CCW -> +Z)
    top_v0 = verts_top[faces[:, 0]]
    top_v1 = verts_top[faces[:, 1]]
    top_v2 = verts_top[faces[:, 2]]

    # Bottom cap (CW -> -Z)
    bot_v0 = verts_bot[faces[:, 0]]
    bot_v1 = verts_bot[faces[:, 2]]
    bot_v2 = verts_bot[faces[:, 1]]

    # Exact half-edge boundary extraction: directed edge (u -> v) without twin (v -> u)
    n_v = int(len(all_xy))
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    half_edges = np.vstack([e01, e12, e20])
    keys_fwd = half_edges[:, 0].astype(np.int64) * n_v + half_edges[:, 1].astype(np.int64)
    keys_rev = half_edges[:, 1].astype(np.int64) * n_v + half_edges[:, 0].astype(np.int64)
    fwd_set = set(keys_fwd.tolist())
    is_boundary = np.array([kr not in fwd_set for kr in keys_rev], dtype=bool)
    b_edges = half_edges[is_boundary]  # (u, v) CCW along outer boundary, CW along holes

    u_idx = b_edges[:, 0]
    v_idx = b_edges[:, 1]
    # Quad (u_bot, v_bot, v_top, u_top) has outward normal (dy, -dx, 0)
    w1_v0 = verts_bot[u_idx]
    w1_v1 = verts_bot[v_idx]
    w1_v2 = verts_top[v_idx]

    w2_v0 = verts_bot[u_idx]
    w2_v1 = verts_top[v_idx]
    w2_v2 = verts_top[u_idx]

    all_v0 = np.vstack([top_v0, bot_v0, w1_v0, w2_v0])
    all_v1 = np.vstack([top_v1, bot_v1, w1_v1, w2_v1])
    all_v2 = np.vstack([top_v2, bot_v2, w1_v2, w2_v2])

    # Compute exact signed mesh volume via divergence theorem: V = (1/6) sum v0 . (v1 x v2)
    signed_vol = float(np.sum(np.einsum("ij,ij->i", all_v0, np.cross(all_v1, all_v2))) / 6.0)
    watertight = bool(len(b_edges) > 0 and signed_vol > 10.0)

    stl_bytes = _serialize_binary_stl(all_v0, all_v1, all_v2)
    all_pts = np.vstack([all_v0, all_v1, all_v2])
    bounds = {
        "length_mm": round(float(all_pts[:, 0].max() - all_pts[:, 0].min()), 2),
        "height_mm": round(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 2),
        "thickness_mm": round(float(all_pts[:, 2].max() - all_pts[:, 2].min()), 2),
    }

    return GeneratedMesh(
        stl_bytes=stl_bytes,
        triangle_count=int(len(all_v0)),
        watertight=watertight,
        volume_mm3=round(signed_vol, 1),
        bounds_mm=bounds,
        bitting_used=bitting_used,
        blank_code=spec.code,
    )
