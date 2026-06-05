from __future__ import annotations

from dataclasses import dataclass
import re
from statistics import mean


@dataclass(frozen=True)
class MeterReading:
    temperature: int
    humidity: int


TEMP_PATTERNS = [
    r"(?:温度|temp(?:erature)?|[tT])\s*[:：=]\s*(-?\d+)",
]
HUM_PATTERNS = [
    r"(?:湿度|hum(?:idity)?|[hH])\s*[:：=]\s*(-?\d+)",
]


def parse_reading(text: str | None) -> MeterReading | None:
    if not text:
        return None

    temp = _first_match(text, TEMP_PATTERNS)
    hum = _first_match(text, HUM_PATTERNS)

    if temp is None or hum is None:
        nums = [int(x) for x in re.findall(r"-?\d+", text)]
        if len(nums) >= 2:
            temp, hum = nums[0], nums[1]

    if temp is None or hum is None:
        return None

    return MeterReading(int(temp), int(hum))


def valid_range(reading: MeterReading, temp_range=(0, 40), hum_range=(0, 90)) -> bool:
    return (
        temp_range[0] <= reading.temperature <= temp_range[1]
        and hum_range[0] <= reading.humidity <= hum_range[1]
    )


def compute_metrics(pairs: list[tuple[MeterReading, MeterReading]], total: int | None = None) -> dict:
    if not pairs:
        return {
            "valid_samples": 0,
            "parse_success_rate": 0.0 if total else 0.0,
            "temp_mae": None,
            "hum_mae": None,
            "joint_mae": None,
            "within_1_rate": 0.0,
            "within_2_rate": 0.0,
            "within_5_rate": 0.0,
        }

    temp_errors = [abs(pred.temperature - gt.temperature) for gt, pred in pairs]
    hum_errors = [abs(pred.humidity - gt.humidity) for gt, pred in pairs]
    joint_errors = [(t + h) / 2 for t, h in zip(temp_errors, hum_errors)]
    denom = total if total is not None and total > 0 else len(pairs)

    return {
        "valid_samples": len(pairs),
        "parse_success_rate": len(pairs) / denom,
        "temp_mae": mean(temp_errors),
        "hum_mae": mean(hum_errors),
        "joint_mae": mean(joint_errors),
        "within_1_rate": _within_rate(temp_errors, hum_errors, 1),
        "within_2_rate": _within_rate(temp_errors, hum_errors, 2),
        "within_5_rate": _within_rate(temp_errors, hum_errors, 5),
    }


def _first_match(text: str, patterns: list[str]) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def _within_rate(temp_errors: list[int], hum_errors: list[int], threshold: int) -> float:
    ok = sum(
        1
        for temp_error, hum_error in zip(temp_errors, hum_errors)
        if temp_error <= threshold and hum_error <= threshold
    )
    return ok / len(temp_errors)
