from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from vlm_meter.prompts import CANONICAL_PROMPT, format_answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VLM dataset from video frames and CSV labels.")
    parser.add_argument("--frames-root", "--frames_root", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="data/train.json")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relative-to", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    frames_root = Path(args.frames_root)
    relative_to = Path(args.relative_to) if args.relative_to else None
    df = pd.read_csv(args.csv)
    required = {"video", "temperature", "humidity"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must include columns: {sorted(required)}")

    dataset = []
    for _, row in df.iterrows():
        folder = frames_root / str(row["video"])
        frames = sorted(folder.glob("*.png"))
        if not frames:
            print(f"[WARN] missing frames: {folder}")
            continue
        if args.k and len(frames) > args.k:
            frames = rng.sample(frames, args.k)
        for frame in frames:
            image_path = frame
            if relative_to is not None:
                image_path = frame.relative_to(relative_to)
            dataset.append(
                {
                    "image": str(image_path).replace("\\", "/"),
                    "messages": [
                        {"role": "user", "content": f"<image>\n{CANONICAL_PROMPT}"},
                        {
                            "role": "assistant",
                            "content": format_answer(int(row["temperature"]), int(row["humidity"])),
                        },
                    ],
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[DONE] saved {len(dataset)} samples to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
