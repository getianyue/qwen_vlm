from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from vlm_meter.crop import crop_image, find_meter_bbox


def test_find_meter_bbox_on_simple_rectangle():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(image, (90, 50), (230, 190), (255, 255, 255), 4)
    result = find_meter_bbox(image, min_area=1000, pad_ratio=0.1)
    crop = crop_image(image, result)
    assert crop.size > 0
    assert not result.used_fallback


def test_find_meter_bbox_fallback_on_blank_image():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    result = find_meter_bbox(image, min_area=1000)
    assert result.used_fallback
    assert crop_image(image, result).size > 0
