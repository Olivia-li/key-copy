"""Entry point for KeyCopy Studio: launches the Web GUI or runs headless CLI STL generation."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(
        description='KeyCopy Studio — 8.5" × 11" Paper Calibration, Keyway Detection & 3D STL Generator'
    )
    parser.add_argument("-s", "--sheet", help='Path to overhead key photo on 8.5" × 11" paper')
    parser.add_argument("-c", "--closeup", help="Optional path to closeup photo of the key")
    parser.add_argument("-o", "--output", default="output_key.stl", help="Output .stl path for CLI mode")
    parser.add_argument("-b", "--blank", default=None, help="Optional override blank code (e.g. SC1, KW1)")
    parser.add_argument("--host", default="127.0.0.1", help="GUI server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8788, help="GUI server port (default: 8788)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args()

    if args.sheet:
        from measurement import analyze_key_images
        from perception import load_rgb_image
        from stl_generation import STLGenerationOptions, generate_key_stl

        sheet_rgb = load_rgb_image(args.sheet)
        closeup_rgb = load_rgb_image(args.closeup) if args.closeup else None
        result = analyze_key_images(
            sheet_rgb=sheet_rgb,
            closeup_rgb=closeup_rgb,
            override_blank_code=args.blank,
        )
        mesh = generate_key_stl(
            result, STLGenerationOptions(blank_code=result.detected_blank_code)
        )
        out_path = Path(args.output)
        out_path.write_bytes(mesh.stl_bytes)
        print(f"Detected Blank : {result.detected_blank_code} ({result.blank_rankings[0]['confidence']*100:.1f}%)")
        print(f"Blade Geometry : length={result.blade_length_mm:.2f} mm, height={result.blade_height_mm:.2f} mm")
        print(f"Decoded Bitting: {result.bitting_code}")
        print(
            f"Saved 3D STL   : {out_path} ({mesh.triangle_count} tris, "
            f"watertight={mesh.watertight}, {mesh.bounds_mm})"
        )
        return

    base_dir = str(Path(__file__).resolve().parent)
    url = f"http://{args.host}:{args.port}"
    print(f"Starting KeyCopy Studio GUI at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    uvicorn.run("server:app", host=args.host, port=args.port, app_dir=base_dir, reload=False)


if __name__ == "__main__":
    main()
