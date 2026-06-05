from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import load_records, save_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split a dataset JSON into train and validation files.")
    parser.add_argument("--input-json", default="data/trains3_crop.json")
    parser.add_argument("--train-out", default="data/train3_split_crop.json")
    parser.add_argument("--val-out", default="data/val3_split_crop.json")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = load_records(args.input_json)
    rng = random.Random(args.seed)
    rng.shuffle(data)
    split = int(len(data) * args.train_ratio)
    train = data[:split]
    val = data[split:]
    save_records(train, args.train_out)
    save_records(val, args.val_out)
    print("train:", len(train))
    print("val:", len(val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
