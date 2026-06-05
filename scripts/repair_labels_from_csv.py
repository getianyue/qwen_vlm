from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import load_records, save_records
from vlm_meter.prompts import CANONICAL_PROMPT, format_answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair dataset labels from annotations CSV by video id.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--labels-csv", default="annotations/labels.csv")
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    labels = load_labels(args.labels_csv)
    records = load_records(args.input_json)
    repaired = 0
    missing = 0

    for record in records:
        video = extract_video_id(str(record.get("image", "")))
        if video not in labels:
            missing += 1
            continue
        temp, hum = labels[video]
        record["messages"] = [
            {"role": "user", "content": f"<image>\n{CANONICAL_PROMPT}"},
            {"role": "assistant", "content": format_answer(temp, hum)},
        ]
        repaired += 1

    output_json = args.output_json or args.input_json
    save_records(records, output_json)
    print("repaired:", repaired)
    print("missing labels:", missing)
    print("saved:", output_json)
    return 0


def load_labels(path: str | Path) -> dict[str, tuple[int, int]]:
    labels: dict[str, tuple[int, int]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[str(row["video"])] = (int(row["temperature"]), int(row["humidity"]))
    return labels


def extract_video_id(image_path: str) -> str:
    match = re.search(r"(video_\d+)", image_path)
    return match.group(1) if match else ""


if __name__ == "__main__":
    raise SystemExit(main())
