from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import load_records, save_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replace image path prefixes in a dataset JSON.")
    parser.add_argument("--input-json", default="data/trains3.json")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--old", default="frames3/")
    parser.add_argument("--new", default="frames3_crop/")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = load_records(args.input_json)
    for record in data:
        record["image"] = str(record["image"]).replace(args.old, args.new)

    output_json = args.output_json or str(Path(args.input_json).with_name(Path(args.input_json).stem + "_crop.json"))
    save_records(data, output_json)
    print("saved:", output_json)
    print("samples:", len(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
