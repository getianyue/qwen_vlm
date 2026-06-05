from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2

from vlm_meter.crop import find_meter_bbox, write_debug_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save meter ROI debug overlays.")
    parser.add_argument("--input-dir", default="frames")
    parser.add_argument("--output-dir", default="debug_roi")
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--max-debug", type=int, default=100)
    parser.add_argument("--min-area", type=int, default=8000)
    parser.add_argument("--pad-ratio", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    count = 0

    for path in sorted(input_dir.rglob(f"*{args.image_ext}")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        result = find_meter_bbox(image, min_area=args.min_area, pad_ratio=args.pad_ratio)
        debug_path = output_dir / path.relative_to(input_dir)
        write_debug_image(image, result, debug_path)
        count += 1
        print("saved:", debug_path, result.reason, f"score={result.score:.3f}")
        if count >= args.max_debug:
            break

    print("\n===================")
    print("debug saved:", count)
    print("===================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
