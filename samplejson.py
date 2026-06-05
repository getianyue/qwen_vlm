from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import load_records, save_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Randomly sample a dataset JSON.")
    parser.add_argument("--input-json", default="data/train2_split_crop.json")
    parser.add_argument("--output-json", default="data/sampled.json")
    parser.add_argument("--num", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = load_records(args.input_json)
    rng = random.Random(args.seed)
    sample_num = min(args.num, len(data))
    sampled = rng.sample(data, sample_num)
    save_records(sampled, args.output_json)
    print("total:", len(data))
    print("sampled:", len(sampled))
    print("saved to:", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
