from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import load_records, normalize_record, save_records, validate_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and optionally normalize a meter VLM dataset.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--report-json", default="")
    parser.add_argument("--normalized-out", default="")
    parser.add_argument("--max-issues", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_records(args.input_json)
    report = validate_records(records, args.base_dir)

    print("total:", report["total"])
    print("parsed:", report["parsed"])
    print("parse_success_rate:", f"{report['parse_success_rate']:.3f}")
    print("duplicate_image_keys:", report["duplicate_image_keys"])
    print("issues:", len(report["issues"]))
    for issue in report["issues"][: args.max_issues]:
        print(issue)

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")

    if args.normalized_out:
        normalized = []
        for record in records:
            try:
                normalized.append(normalize_record(record))
            except ValueError:
                pass
        save_records(normalized, args.normalized_out)
        print("normalized:", len(normalized), "saved to:", args.normalized_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
