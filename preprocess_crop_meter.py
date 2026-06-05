from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.crop import crop_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop meter ROI from image folders.")
    parser.add_argument("--input-dir", default="frames3")
    parser.add_argument("--output-dir", default="frames3_crop")
    parser.add_argument("--debug-dir", default="")
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--min-area", type=int, default=8000)
    parser.add_argument("--pad-ratio", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    total = 0
    saved = 0
    fallback = 0
    failed = 0

    for path in sorted(input_dir.rglob(f"*{args.image_ext}")):
        total += 1
        rel_path = path.relative_to(input_dir)
        output_path = output_dir / rel_path
        debug_path = debug_dir / rel_path if debug_dir is not None else None
        result = crop_file(
            path,
            output_path,
            debug_path=debug_path,
            min_area=args.min_area,
            pad_ratio=args.pad_ratio,
        )
        if result is None:
            failed += 1
        else:
            saved += 1
            fallback += int(result.used_fallback)
            print("saved:", output_path, result.reason, f"score={result.score:.3f}")

        if args.limit and total >= args.limit:
            break

    print("\n===================")
    print("total    :", total)
    print("saved    :", saved)
    print("fallback :", fallback)
    print("failed   :", failed)
    print("===================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
