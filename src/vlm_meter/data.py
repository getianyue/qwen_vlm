from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .metrics import MeterReading, parse_reading, valid_range
from .prompts import CANONICAL_PROMPT, format_answer


@dataclass
class ValidationIssue:
    index: int
    image: str
    reason: str


def load_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a list: {path}")
    return data


def save_records(records: list[dict[str, Any]], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sample_answer(record: dict[str, Any]) -> str:
    messages = record.get("messages") or []
    if len(messages) < 2:
        return ""
    return str(messages[1].get("content", ""))


def normalize_record(record: dict[str, Any], prompt: str = CANONICAL_PROMPT) -> dict[str, Any]:
    reading = parse_reading(sample_answer(record))
    if reading is None:
        raise ValueError(f"Cannot parse label for image: {record.get('image', '')}")

    return {
        "image": str(record["image"]).replace("\\", "/"),
        "messages": [
            {
                "role": "user",
                "content": f"<image>\n{prompt}",
            },
            {
                "role": "assistant",
                "content": format_answer(reading.temperature, reading.humidity),
            },
        ],
    }


def validate_records(records: list[dict[str, Any]], base_dir: str | Path | None = None) -> dict[str, Any]:
    issues: list[ValidationIssue] = []
    parsed: list[MeterReading] = []
    image_counts = Counter(str(record.get("image", "")) for record in records)
    root = Path(base_dir) if base_dir else None

    for idx, record in enumerate(records):
        image = str(record.get("image", ""))
        if not image:
            issues.append(ValidationIssue(idx, image, "missing image"))
            continue

        if root is not None and not (root / image).exists():
            issues.append(ValidationIssue(idx, image, "missing image file"))

        reading = parse_reading(sample_answer(record))
        if reading is None:
            issues.append(ValidationIssue(idx, image, "unparseable label"))
            continue

        if not valid_range(reading):
            issues.append(ValidationIssue(idx, image, "label out of expected range"))

        parsed.append(reading)

    duplicate_images = sum(1 for count in image_counts.values() if count > 1)
    return {
        "total": len(records),
        "parsed": len(parsed),
        "parse_success_rate": len(parsed) / len(records) if records else 0.0,
        "duplicate_image_keys": duplicate_images,
        "issues": [issue.__dict__ for issue in issues],
    }
