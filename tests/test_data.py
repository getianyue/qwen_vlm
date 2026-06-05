from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_meter.data import normalize_record, validate_records


def test_normalize_record_rewrites_prompt_and_answer():
    record = {
        "image": "frames/a.png",
        "messages": [
            {"role": "user", "content": "<image>\nold"},
            {"role": "assistant", "content": "T=25,H=62"},
        ],
    }
    normalized = normalize_record(record)
    assert "读取图像中机械温湿度计" in normalized["messages"][0]["content"]
    assert normalized["messages"][1]["content"] == "温度：25℃；湿度：62%"


def test_validate_records_reports_parse_rate():
    records = [
        {"image": "a.png", "messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "温度：1℃；湿度：2%"}]},
        {"image": "b.png", "messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "bad"}]},
    ]
    report = validate_records(records)
    assert report["total"] == 2
    assert report["parsed"] == 1
    assert report["parse_success_rate"] == 0.5
