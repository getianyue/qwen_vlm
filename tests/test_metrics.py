from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.metrics import MeterReading, compute_metrics, parse_reading
from vlm_meter.prompts import format_answer


def test_parse_chinese_answer():
    assert parse_reading("温度：25℃；湿度：62%") == MeterReading(25, 62)


def test_parse_fallback_numbers_from_mojibake_label():
    assert parse_reading("娓╁害锛?5鈩冿紱婀垮害锛?2%") == MeterReading(5, 2)


def test_format_answer_is_canonical():
    assert format_answer(25, 62) == "温度：25℃；湿度：62%"


def test_compute_metrics():
    metrics = compute_metrics(
        [
            (MeterReading(20, 50), MeterReading(21, 49)),
            (MeterReading(30, 70), MeterReading(33, 75)),
        ],
        total=4,
    )
    assert metrics["valid_samples"] == 2
    assert metrics["parse_success_rate"] == 0.5
    assert metrics["temp_mae"] == 2
    assert metrics["hum_mae"] == 3
    assert metrics["within_1_rate"] == 0.5
