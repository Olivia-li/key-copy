"""FastAPI backend for KeyCopy Studio (8.5x11 calibration, blank classification, and 3D STL generation)."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from key_specs import KEY_BLANKS
from measurement import KeyMeasurementResult, analyze_key_images, decode_cuts_for_blank
from perception import load_rgb_image
from stl_generation import STLGenerationOptions, build_parametric_cut_curve, generate_key_stl

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"

app = FastAPI(title="KeyCopy Studio", version="2.0.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class STLOptionsPayload(BaseModel):
    blank_code: Optional[str] = None
    cut_mode: str = "parametric"
    bow_mode: str = "clean"
    custom_bitting: Optional[List[int]] = None
    include_grooves: bool = True
    xy_offset_mm: float = -0.04
    thickness_offset_mm: float = 0.0
    bow_label: str = ""


class AnalyzeRequest(BaseModel):
    sheet_image_b64: Optional[str] = None
    closeup_image_b64: Optional[str] = None
    sample_id: Optional[str] = None
    custom_corners: Optional[List[List[float]]] = None
    paper_size: str = "letter"
    override_blank_code: Optional[str] = None
    stl_options: STLOptionsPayload = STLOptionsPayload()


class SessionCache:
    measurement: Optional[KeyMeasurementResult] = None
    stl_bytes: Optional[bytes] = None
    stl_filename: str = "key_copy.stl"


STATE = SessionCache()


def _decode_data_url(data_url: str) -> np.ndarray:
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    img_bytes = base64.b64decode(raw)
    return load_rgb_image(img_bytes)


def _encode_rgb_data_url(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 88, max_dim: int = 1200) -> str:
    arr = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_response_payload(
    m: KeyMeasurementResult,
    opts_payload: STLOptionsPayload,
    sheet_rgb: Optional[np.ndarray] = None,
) -> Dict:
    blank_code = opts_payload.blank_code or m.detected_blank_code
    if blank_code not in KEY_BLANKS:
        blank_code = m.detected_blank_code
    spec = KEY_BLANKS[blank_code]

    pin_cuts, auto_bitting_str = decode_cuts_for_blank(
        spec, m.profile_x_mm, m.remaining_height_mm
    )
    if opts_payload.custom_bitting and len(opts_payload.custom_bitting) == spec.pin_count:
        active_bitting = [
            int(np.clip(c, spec.min_code, spec.max_code)) for c in opts_payload.custom_bitting
        ]
        for pc, code in zip(pin_cuts, active_bitting):
            pc["active_code"] = code
            pc["active_remaining_mm"] = spec.code_to_remaining_mm(code)
    else:
        active_bitting = [int(pc["snapped_code"]) for pc in pin_cuts]
        for pc in pin_cuts:
            pc["active_code"] = int(pc["snapped_code"])
            pc["active_remaining_mm"] = pc["snapped_remaining_mm"]

    stl_opts = STLGenerationOptions(
        blank_code=blank_code,
        cut_mode=opts_payload.cut_mode,
        bow_mode=opts_payload.bow_mode,
        custom_bitting=active_bitting,
        include_grooves=opts_payload.include_grooves,
        xy_offset_mm=opts_payload.xy_offset_mm,
        thickness_offset_mm=opts_payload.thickness_offset_mm,
        bow_label=opts_payload.bow_label,
    )
    mesh = generate_key_stl(m, stl_opts)

    bitting_str = "".join(str(c) for c in mesh.bitting_used)
    STATE.stl_bytes = mesh.stl_bytes
    STATE.stl_filename = f"key_{blank_code}_{bitting_str}.stl"

    blade_len_spec = spec.blade_length_mm if spec.code != "CUSTOM" else m.blade_length_mm
    param_x = np.linspace(0.0, blade_len_spec, 160)
    param_y = build_parametric_cut_curve(spec, active_bitting, param_x, blade_length_mm=blade_len_spec)

    uy, ux = np.where(m.aligned_mask)
    x0_px = float(ux.min())

    payload: Dict = {
        "calibration": m.calibration_info,
        "measurements": {
            "total_length_mm": m.total_length_mm,
            "bow_height_mm": m.bow_height_mm,
            "shoulder_x_mm": m.shoulder_x_mm,
            "collar_x_mm": m.collar_x_mm,
            "blade_length_mm": m.blade_length_mm,
            "blade_height_mm": m.blade_height_mm,
            "cuts_originally_down": m.cuts_originally_down,
        },
        "blade_overlay": {
            "image_b64": _encode_rgb_data_url(m.aligned_rgb, fmt="PNG", max_dim=1200),
            "width_px": int(m.aligned_rgb.shape[1]),
            "height_px": int(m.aligned_rgb.shape[0]),
            "px_per_mm": round(float(m.px_per_mm), 4),
            "x0_px": round(x0_px, 2),
            "shoulder_x_px": round(float(m.shoulder_x_px), 2),
            "tip_x_px": round(float(m.tip_x_px), 2),
            "spine_y_px": round(float(m.spine_y_px), 2),
            "profile_x_mm": np.round(m.profile_x_mm, 3).tolist(),
            "remaining_height_mm": np.round(m.remaining_height_mm, 3).tolist(),
            "parametric_x_mm": np.round(param_x, 3).tolist(),
            "parametric_y_mm": np.round(param_y, 3).tolist(),
        },
        "detected_blank_code": m.detected_blank_code,
        "active_blank_code": blank_code,
        "blank_spec": spec.to_dict(),
        "blank_rankings": m.blank_rankings,
        "pin_cuts": pin_cuts,
        "measured_bitting_code": auto_bitting_str,
        "active_bitting_code": bitting_str,
        "mesh": {
            "stl_b64": base64.b64encode(mesh.stl_bytes).decode("ascii"),
            "filename": STATE.stl_filename,
            "triangle_count": mesh.triangle_count,
            "watertight": mesh.watertight,
            "volume_mm3": mesh.volume_mm3,
            "bounds_mm": mesh.bounds_mm,
            "bitting_used": mesh.bitting_used,
        },
    }

    if sheet_rgb is not None:
        payload["sheet_preview"] = {
            "image_b64": _encode_rgb_data_url(sheet_rgb, fmt="JPEG", quality=86, max_dim=1400),
            "orig_width_px": int(sheet_rgb.shape[1]),
            "orig_height_px": int(sheet_rgb.shape[0]),
        }

    return payload


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/blanks")
def list_blanks():
    return {"blanks": {code: spec.to_dict() for code, spec in KEY_BLANKS.items()}}


@app.get("/api/samples")
def list_samples():
    samples = []
    s_sheet = SAMPLES_DIR / "sample_sheet.jpg"
    s_close = SAMPLES_DIR / "sample_closeup.jpg"
    if s_sheet.exists():
        samples.append(
            {
                "id": "paper_sc1",
                "name": '8.5" × 11" Paper + Brass Key Closeup',
                "has_closeup": s_close.exists(),
            }
        )
    legacy = BASE_DIR / "test-key.png"
    if legacy.exists():
        samples.append(
            {
                "id": "legacy_medeco",
                "name": "Legacy Grid Key (Medeco 6-Pin)",
                "has_closeup": False,
            }
        )
    return {"samples": samples}


@app.get("/api/sample-images/{sample_id}")
def get_sample_images(sample_id: str):
    if sample_id == "paper_sc1":
        s_sheet = SAMPLES_DIR / "sample_sheet.jpg"
        s_close = SAMPLES_DIR / "sample_closeup.jpg"
        if not s_sheet.exists():
            raise HTTPException(status_code=404, detail="Sample sheet photo not found.")
        sheet_rgb = load_rgb_image(str(s_sheet))
        res = {
            "sheet_b64": _encode_rgb_data_url(sheet_rgb, fmt="JPEG", quality=90, max_dim=1200),
            "closeup_b64": None,
        }
        if s_close.exists():
            close_rgb = load_rgb_image(str(s_close))
            res["closeup_b64"] = _encode_rgb_data_url(close_rgb, fmt="JPEG", quality=90, max_dim=1200)
        return res
    if sample_id == "legacy_medeco":
        legacy = BASE_DIR / "test-key.png"
        if not legacy.exists():
            raise HTTPException(status_code=404, detail="Legacy sample not found.")
        rgb = load_rgb_image(str(legacy))
        return {
            "sheet_b64": _encode_rgb_data_url(rgb, fmt="JPEG", quality=90, max_dim=1200),
            "closeup_b64": None,
        }
    raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'")


@app.post("/api/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    sheet_rgb: Optional[np.ndarray] = None
    closeup_rgb: Optional[np.ndarray] = None

    if req.sample_id == "paper_sc1":
        s_sheet = SAMPLES_DIR / "sample_sheet.jpg"
        s_close = SAMPLES_DIR / "sample_closeup.jpg"
        if not s_sheet.exists():
            raise HTTPException(status_code=404, detail="Sample sheet image missing.")
        sheet_rgb = load_rgb_image(str(s_sheet))
        if s_close.exists():
            closeup_rgb = load_rgb_image(str(s_close))
    elif req.sample_id == "legacy_medeco":
        legacy = BASE_DIR / "test-key.png"
        if not legacy.exists():
            raise HTTPException(status_code=404, detail="Legacy test-key.png missing.")
        sheet_rgb = load_rgb_image(str(legacy))
    else:
        if not req.sheet_image_b64:
            raise HTTPException(
                status_code=400,
                detail='Please provide an overhead 8.5" × 11" sheet photo (or select a sample).',
            )
        sheet_rgb = _decode_data_url(req.sheet_image_b64)
        if req.closeup_image_b64:
            closeup_rgb = _decode_data_url(req.closeup_image_b64)

    if req.paper_size.lower() == "a4":
        pw_in, ph_in = 297.0 / 25.4, 210.0 / 25.4
    else:
        pw_in, ph_in = 11.0, 8.5

    try:
        measurement = analyze_key_images(
            sheet_rgb=sheet_rgb,
            closeup_rgb=closeup_rgb,
            custom_corners_px=req.custom_corners,
            override_blank_code=req.override_blank_code,
            paper_width_in=pw_in,
            paper_height_in=ph_in,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Key analysis failed: {exc}") from exc

    STATE.measurement = measurement
    opts = req.stl_options
    if req.override_blank_code:
        opts.blank_code = req.override_blank_code
    return _build_response_payload(measurement, opts, sheet_rgb=sheet_rgb)


@app.post("/api/regenerate-stl")
def regenerate_stl_endpoint(opts: STLOptionsPayload):
    if STATE.measurement is None:
        raise HTTPException(status_code=400, detail="Run key image analysis first.")
    return _build_response_payload(STATE.measurement, opts, sheet_rgb=None)


@app.get("/api/download.stl")
def download_stl():
    if STATE.stl_bytes is None:
        raise HTTPException(status_code=404, detail="No STL generated yet.")
    return Response(
        content=STATE.stl_bytes,
        media_type="model/stl",
        headers={"Content-Disposition": f'attachment; filename="{STATE.stl_filename}"'},
    )
