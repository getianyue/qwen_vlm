from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from vlm_meter.augment import enhance_meter_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate controlled meter image augmentations.")
    parser.add_argument("--input-dir", default="frames2_crop")
    parser.add_argument("--output-dir", default="frames2_enhanced")
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--strength", choices=["light", "medium", "heavy"], default="medium")
    parser.add_argument("--output-size", type=int, default=672)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    count = 0

    for path in sorted(input_dir.rglob(f"*{args.image_ext}")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        enhanced = enhance_meter_image(image, rng=rng, strength=args.strength, output_size=args.output_size)
        save_path = output_dir / path.relative_to(input_dir)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), enhanced)
        count += 1
        print("saved:", save_path)
        if args.limit and count >= args.limit:
            break

    print("\n===================")
    print("enhanced:", count)
    print("===================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
