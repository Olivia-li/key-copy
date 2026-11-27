"""Key blank specifications and multi-cue offline keyway classifier."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class MillingGroove:
    """Longitudinal milling groove along the key blade.

    y_from_spine_mm: Center distance from the flat back spine of the blade (mm).
    width_mm: Groove width across Y (mm).
    depth_mm: Groove cut depth into Z face (mm).
    shape: 'rect' | 'v' | 'round'
    """

    y_from_spine_mm: float
    width_mm: float
    depth_mm: float
    shape: str = "round"


@dataclass(frozen=True)
class KeyBlankSpec:
    code: str
    name: str
    manufacturer: str
    pin_count: int
    blade_length_mm: float       # Plug-stop shoulder to tip
    blade_height_mm: float       # Uncut blade height (spine to uncut edge)
    blade_thickness_mm: float    # Nominal blank thickness
    first_pin_mm: float          # Shoulder stop to Pin 1 center
    pin_spacing_mm: float        # Center-to-center spacing between adjacent pins
    root_depth_0_mm: float       # Remaining metal height from spine for #0 / shallowest cut
    depth_inc_mm: float          # Depth step per bitting number
    min_code: int                # Usually 0 or 1
    max_code: int                # Usually 6, 7, or 9
    macs: int                    # Maximum Adjacent Cut Specification
    cut_angle_deg: float         # Included V-cut angle (typically 90 or 100 deg)
    flat_width_mm: float         # Flat bottom plateau width of each pin cut
    shoulder_type: str           # 'double' | 'bottom' | 'top'
    # Grooves when viewing key with bow on LEFT and cuts on TOP ("obverse / left face")
    grooves_obverse: Tuple[MillingGroove, ...] = field(default_factory=tuple)
    # Grooves on opposite face ("reverse / right face")
    grooves_reverse: Tuple[MillingGroove, ...] = field(default_factory=tuple)
    aliases: Tuple[str, ...] = field(default_factory=tuple)

    def pin_positions_mm(self) -> List[float]:
        return [
            round(self.first_pin_mm + i * self.pin_spacing_mm, 3)
            for i in range(self.pin_count)
        ]

    def code_to_remaining_mm(self, code: int) -> float:
        clamped = max(self.min_code, min(self.max_code, int(code)))
        steps = clamped - self.min_code if self.min_code == 1 else clamped
        return round(self.root_depth_0_mm - steps * self.depth_inc_mm, 3)

    def remaining_mm_to_code(self, remaining_mm: float) -> Tuple[int, float]:
        """Return nearest integer bitting code and residual error (mm)."""
        raw_steps = (self.root_depth_0_mm - remaining_mm) / max(self.depth_inc_mm, 1e-6)
        raw_code = raw_steps + (1 if self.min_code == 1 else 0)
        snapped = int(np.clip(np.round(raw_code), self.min_code, self.max_code))
        expected_rem = self.code_to_remaining_mm(snapped)
        return snapped, float(remaining_mm - expected_rem)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["pin_positions_mm"] = self.pin_positions_mm()
        return d


KEY_BLANKS: Dict[str, KeyBlankSpec] = {
    "SC1": KeyBlankSpec(
        code="SC1",
        name="Schlage SC1 (5-Pin C Keyway)",
        manufacturer="Schlage",
        pin_count=5,
        blade_length_mm=26.40,
        blade_height_mm=8.65,
        blade_thickness_mm=2.03,
        first_pin_mm=5.87,       # 0.231"
        pin_spacing_mm=3.967,    # 0.1562"
        root_depth_0_mm=8.51,    # #0 = 0.335"
        depth_inc_mm=0.381,      # 0.015" per step
        min_code=0,
        max_code=9,
        macs=7,
        cut_angle_deg=100.0,
        flat_width_mm=0.79,      # 0.031"
        shoulder_type="double",
        # Authentic Schlage C keyway offset warding grooves
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.35, width_mm=1.35, depth_mm=0.62, shape="rect"),
            MillingGroove(y_from_spine_mm=5.65, width_mm=1.55, depth_mm=0.58, shape="round"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=0.70, width_mm=0.75, depth_mm=0.42, shape="v"),
            MillingGroove(y_from_spine_mm=3.95, width_mm=1.85, depth_mm=0.66, shape="rect"),
            MillingGroove(y_from_spine_mm=6.95, width_mm=1.40, depth_mm=0.52, shape="round"),
        ),
        aliases=("SCHLAGE", "SC1", "1145", "68"),
    ),
    "SC4": KeyBlankSpec(
        code="SC4",
        name="Schlage SC4 (6-Pin C Keyway)",
        manufacturer="Schlage",
        pin_count=6,
        blade_length_mm=30.35,
        blade_height_mm=8.65,
        blade_thickness_mm=2.03,
        first_pin_mm=5.87,
        pin_spacing_mm=3.967,
        root_depth_0_mm=8.51,
        depth_inc_mm=0.381,
        min_code=0,
        max_code=9,
        macs=7,
        cut_angle_deg=100.0,
        flat_width_mm=0.79,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.35, width_mm=1.35, depth_mm=0.62, shape="rect"),
            MillingGroove(y_from_spine_mm=5.65, width_mm=1.55, depth_mm=0.58, shape="round"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=0.70, width_mm=0.75, depth_mm=0.42, shape="v"),
            MillingGroove(y_from_spine_mm=3.95, width_mm=1.85, depth_mm=0.66, shape="rect"),
            MillingGroove(y_from_spine_mm=6.95, width_mm=1.40, depth_mm=0.52, shape="round"),
        ),
        aliases=("SC4", "1145A"),
    ),
    "KW1": KeyBlankSpec(
        code="KW1",
        name="Kwikset KW1 (5-Pin Standard)",
        manufacturer="Kwikset",
        pin_count=5,
        blade_length_mm=28.83,   # 1.135"
        blade_height_mm=8.51,    # 0.335"
        blade_thickness_mm=2.06,
        first_pin_mm=6.27,       # 0.247"
        pin_spacing_mm=3.81,     # 0.150"
        root_depth_0_mm=8.36,    # #1 = 0.329"
        depth_inc_mm=0.584,      # 0.023" per step
        min_code=1,
        max_code=7,
        macs=4,
        cut_angle_deg=90.0,
        flat_width_mm=1.02,      # 0.040"
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.70, width_mm=1.95, depth_mm=0.64, shape="rect"),
            MillingGroove(y_from_spine_mm=6.10, width_mm=1.60, depth_mm=0.58, shape="rect"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=4.35, width_mm=2.15, depth_mm=0.66, shape="rect"),
        ),
        aliases=("KWIKSET", "KW1", "1176", "66"),
    ),
    "KW10": KeyBlankSpec(
        code="KW10",
        name="Kwikset KW10 / KW11 (6-Pin)",
        manufacturer="Kwikset",
        pin_count=6,
        blade_length_mm=32.64,
        blade_height_mm=8.51,
        blade_thickness_mm=2.06,
        first_pin_mm=6.27,
        pin_spacing_mm=3.81,
        root_depth_0_mm=8.36,
        depth_inc_mm=0.584,
        min_code=1,
        max_code=7,
        macs=4,
        cut_angle_deg=90.0,
        flat_width_mm=1.02,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.70, width_mm=1.95, depth_mm=0.64, shape="rect"),
            MillingGroove(y_from_spine_mm=6.10, width_mm=1.60, depth_mm=0.58, shape="rect"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=4.35, width_mm=2.15, depth_mm=0.66, shape="rect"),
        ),
        aliases=("KW10", "KW11", "A1176ST"),
    ),
    "WR5": KeyBlankSpec(
        code="WR5",
        name="Weiser WR5 (5-Pin)",
        manufacturer="Weiser",
        pin_count=5,
        blade_length_mm=27.94,
        blade_height_mm=8.56,
        blade_thickness_mm=2.03,
        first_pin_mm=6.02,       # 0.237"
        pin_spacing_mm=3.967,    # 0.1562"
        root_depth_0_mm=8.15,
        depth_inc_mm=0.457,      # 0.018"
        min_code=0,
        max_code=7,
        macs=5,
        cut_angle_deg=95.0,
        flat_width_mm=0.89,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.85, width_mm=1.70, depth_mm=0.60, shape="rect"),
            MillingGroove(y_from_spine_mm=5.90, width_mm=1.40, depth_mm=0.55, shape="round"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=4.20, width_mm=1.95, depth_mm=0.62, shape="rect"),
        ),
        aliases=("WEISER", "WR5", "WR3", "1054WB"),
    ),
    "Y1": KeyBlankSpec(
        code="Y1",
        name="Yale Y1 (5-Pin Paraffin Keyway)",
        manufacturer="Yale",
        pin_count=5,
        blade_length_mm=27.43,
        blade_height_mm=8.25,
        blade_thickness_mm=2.08,
        first_pin_mm=5.08,       # 0.200"
        pin_spacing_mm=4.191,    # 0.165"
        root_depth_0_mm=8.13,
        depth_inc_mm=0.483,      # 0.019"
        min_code=0,
        max_code=9,
        macs=5,
        cut_angle_deg=90.0,
        flat_width_mm=0.76,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.20, width_mm=1.45, depth_mm=0.65, shape="round"),
            MillingGroove(y_from_spine_mm=5.30, width_mm=1.65, depth_mm=0.65, shape="round"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=3.75, width_mm=1.80, depth_mm=0.68, shape="round"),
        ),
        aliases=("YALE", "Y1", "999", "8"),
    ),
    "M1": KeyBlankSpec(
        code="M1",
        name="Master Lock M1 (4-Pin Padlock)",
        manufacturer="Master Lock",
        pin_count=4,
        blade_length_mm=20.60,
        blade_height_mm=7.37,
        blade_thickness_mm=1.93,
        first_pin_mm=4.70,       # 0.185"
        pin_spacing_mm=3.175,    # 0.125"
        root_depth_0_mm=7.14,
        depth_inc_mm=0.381,      # 0.015"
        min_code=0,
        max_code=7,
        macs=5,
        cut_angle_deg=90.0,
        flat_width_mm=0.76,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.40, width_mm=1.45, depth_mm=0.52, shape="rect"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=4.20, width_mm=1.55, depth_mm=0.54, shape="rect"),
        ),
        aliases=("MASTER", "M1", "1092"),
    ),
    "MED6": KeyBlankSpec(
        code="MED6",
        name="Medeco Commercial 6-Pin",
        manufacturer="Medeco / ASSA ABLOY",
        pin_count=6,
        blade_length_mm=31.50,
        blade_height_mm=8.60,
        blade_thickness_mm=2.15,
        first_pin_mm=6.10,       # 0.240"
        pin_spacing_mm=4.318,    # 0.170"
        root_depth_0_mm=8.20,
        depth_inc_mm=0.635,      # 0.025"
        min_code=1,
        max_code=6,
        macs=4,
        cut_angle_deg=90.0,
        flat_width_mm=0.65,
        shoulder_type="double",
        grooves_obverse=(
            MillingGroove(y_from_spine_mm=2.10, width_mm=1.40, depth_mm=0.60, shape="rect"),
            MillingGroove(y_from_spine_mm=5.40, width_mm=1.75, depth_mm=0.65, shape="rect"),
        ),
        grooves_reverse=(
            MillingGroove(y_from_spine_mm=3.65, width_mm=1.90, depth_mm=0.66, shape="rect"),
        ),
        aliases=("MEDECO", "ASSA ABLOY", "1515", "MED6"),
    ),
    "CUSTOM": KeyBlankSpec(
        code="CUSTOM",
        name="Custom / Direct Silhouette Trace",
        manufacturer="Generic",
        pin_count=5,
        blade_length_mm=27.0,
        blade_height_mm=8.6,
        blade_thickness_mm=2.03,
        first_pin_mm=5.87,
        pin_spacing_mm=3.97,
        root_depth_0_mm=8.50,
        depth_inc_mm=0.381,
        min_code=0,
        max_code=9,
        macs=7,
        cut_angle_deg=100.0,
        flat_width_mm=0.80,
        shoulder_type="double",
        grooves_obverse=(),
        grooves_reverse=(),
        aliases=("CUSTOM",),
    ),
}


def classify_key_blank(
    blade_length_mm: float,
    blade_height_mm: float,
    x_profile_mm: np.ndarray,
    remaining_profile_mm: np.ndarray,
    groove_profile_norm: Optional[np.ndarray] = None,
    groove_y_mm: Optional[np.ndarray] = None,
    cuts_originally_down: bool = False,
    ocr_text: str = "",
) -> List[Dict]:
    """Rank standard key blanks using metric blade geometry, cut spacing, grooves, and optional OCR."""
    candidates = [spec for code, spec in KEY_BLANKS.items() if code != "CUSTOM"]
    ocr_upper = (ocr_text or "").upper()

    # Estimate local minima (cut valleys) on the measured blade profile
    valleys_x: List[float] = []
    if len(x_profile_mm) > 20:
        # Smooth profile slightly (~0.4 mm window)
        step = float(np.median(np.diff(x_profile_mm))) if len(x_profile_mm) > 1 else 0.1
        win = max(3, int(round(0.6 / max(step, 0.02))))
        kernel = np.ones(win) / win
        smooth = np.convolve(remaining_profile_mm, kernel, mode="same")
        min_sep = max(3, int(round(2.8 / max(step, 0.02))))
        for idx in range(min_sep, len(smooth) - min_sep):
            xm = float(x_profile_mm[idx])
            if xm < 3.5 or xm > blade_length_mm - 2.3:
                continue
            window = smooth[idx - min_sep : idx + min_sep + 1]
            if smooth[idx] <= np.min(window) + 1e-4 and (np.max(window) - smooth[idx]) > 0.12:
                if not valleys_x or (xm - valleys_x[-1]) > 2.5:
                    valleys_x.append(xm)

    raw_scores = []
    for spec in candidates:
        reasons: List[str] = []

        # 1. Blade length match (very discriminative: M1=20.6, SC1=26.4, Y1=27.4, KW1=28.8, SC4=30.4, KW10=32.6)
        len_err = abs(blade_length_mm - spec.blade_length_mm)
        len_score = float(np.exp(-0.5 * (len_err / 1.35) ** 2))
        reasons.append(f"Blade length {blade_length_mm:.1f}mm vs {spec.blade_length_mm:.1f}mm")

        # 2. Uncut blade height match
        h_err = abs(blade_height_mm - spec.blade_height_mm)
        h_score = float(np.exp(-0.5 * (h_err / 0.45) ** 2))

        # 3. Pin position & bitting quantization fit
        pins = spec.pin_positions_mm()
        in_bounds = all(p < blade_length_mm - 2.0 for p in pins)
        pin_fit_score = 0.5
        if len(x_profile_mm) > 10:
            quant_errs = []
            valley_align_errs = []
            for p in pins:
                if p <= x_profile_mm[-1]:
                    rem = float(np.interp(p, x_profile_mm, remaining_profile_mm))
                    _, q_err = spec.remaining_mm_to_code(rem)
                    quant_errs.append(abs(q_err))
                    if valleys_x:
                        nearest_v = min(abs(v - p) for v in valleys_x)
                        valley_align_errs.append(nearest_v)
            mean_q = float(np.mean(quant_errs)) if quant_errs else 0.3
            q_score = float(np.exp(-0.5 * (mean_q / max(spec.depth_inc_mm * 0.45, 0.15)) ** 2))
            if valley_align_errs:
                # Valleys only appear at pins where neighboring cuts are shallower, so take best-aligned subset
                best_v = sorted(valley_align_errs)[: max(2, min(len(valley_align_errs), len(valleys_x)))]
                v_score = float(np.exp(-0.5 * (float(np.mean(best_v)) / 0.65) ** 2))
                pin_fit_score = 0.55 * v_score + 0.45 * q_score
            else:
                pin_fit_score = q_score
        if not in_bounds:
            pin_fit_score *= 0.25

        # 4. Cross-section milling groove correlation
        groove_score = 0.5
        if groove_profile_norm is not None and groove_y_mm is not None and len(groove_y_mm) > 8:
            # Determine which face is visible:
            # Bow on LEFT + cuts UP => obverse; Bow on LEFT + cuts DOWN => reverse
            expected_grooves = spec.grooves_reverse if cuts_originally_down else spec.grooves_obverse
            synth_darkness = np.zeros_like(groove_y_mm, dtype=np.float64)
            for g in expected_grooves:
                sigma = max(g.width_mm * 0.42, 0.25)
                synth_darkness += (g.depth_mm / 0.65) * np.exp(
                    -0.5 * ((groove_y_mm - g.y_from_spine_mm) / sigma) ** 2
                )
            if np.std(synth_darkness) > 1e-5 and np.std(groove_profile_norm) > 1e-5:
                s_norm = (synth_darkness - np.mean(synth_darkness)) / np.std(synth_darkness)
                # Darker pixels in image correspond to shadow inside milled groove
                obs_dark = -((groove_profile_norm - np.mean(groove_profile_norm)) / np.std(groove_profile_norm))
                corr = float(np.clip(np.mean(s_norm * obs_dark), -1.0, 1.0))
                groove_score = 0.5 + 0.5 * corr
                if corr > 0.25:
                    reasons.append(f"Milling groove correlation +{corr:.2f}")

        # 5. Optional stamped text match
        ocr_boost = 0.0
        for alias in spec.aliases:
            if len(alias) >= 2 and alias in ocr_upper:
                ocr_boost = 0.35
                reasons.append(f"Bow stamp matched '{alias}'")
                break

        total = (
            0.46 * len_score
            + 0.14 * h_score
            + 0.25 * pin_fit_score
            + 0.15 * groove_score
            + ocr_boost
        )
        raw_scores.append((spec, total, reasons))

    raw_scores.sort(key=lambda item: item[1], reverse=True)
    # Softmax-style calibrated probabilities for top display
    vals = np.array([s[1] for s in raw_scores], dtype=np.float64)
    logits = (vals - np.max(vals)) * 7.5
    probs = np.exp(logits) / np.sum(np.exp(logits))

    results = []
    for (spec, score, reasons), prob in zip(raw_scores, probs):
        results.append(
            {
                "code": spec.code,
                "name": spec.name,
                "manufacturer": spec.manufacturer,
                "pin_count": spec.pin_count,
                "score": round(float(score), 4),
                "confidence": round(float(prob), 4),
                "reasons": reasons,
            }
        )
    return results
