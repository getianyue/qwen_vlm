from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CropResult:
    bbox: tuple[int, int, int, int]
    reason: str
    score: float
    used_fallback: bool = False


def find_meter_bbox(
    image: np.ndarray,
    min_area: int = 8000,
    pad_ratio: float = 0.25,
    max_area_ratio: float = 0.92,
) -> CropResult:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    edges = cv2.Canny(blur, 40, 120)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        box_area_ratio = (bw * bh) / max(1, w * h)
        if box_area_ratio > max_area_ratio:
            continue
        score = _score_bbox((x, y, bw, bh), (w, h), edges)
        candidates.append((score, (x, y, bw, bh)))

    if not candidates:
        return CropResult(
            bbox=_center_fallback_bbox(w, h),
            reason="fallback_center_crop_no_candidate",
            score=0.0,
            used_fallback=True,
        )

    score, bbox = max(candidates, key=lambda item: item[0])
    return CropResult(
        bbox=_pad_bbox(bbox, w, h, pad_ratio),
        reason="candidate_scored",
        score=score,
    )


def crop_image(image: np.ndarray, result: CropResult) -> np.ndarray:
    x1, y1, x2, y2 = result.bbox
    return image[y1:y2, x1:x2]


def crop_file(
    input_path: str | Path,
    output_path: str | Path,
    debug_path: str | Path | None = None,
    min_area: int = 8000,
    pad_ratio: float = 0.25,
) -> CropResult | None:
    input_path = Path(input_path)
    image = cv2.imread(str(input_path))
    if image is None:
        return None

    result = find_meter_bbox(image, min_area=min_area, pad_ratio=pad_ratio)
    cropped = crop_image(image, result)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cropped)

    if debug_path is not None:
        write_debug_image(image, result, debug_path)

    return result


def write_debug_image(image: np.ndarray, result: CropResult, debug_path: str | Path) -> None:
    debug = image.copy()
    x1, y1, x2, y2 = result.bbox
    color = (0, 255, 255) if result.used_fallback else (0, 255, 0)
    cv2.rectangle(debug, (x1, y1), (x2, y2), color, 3)
    cv2.putText(
        debug,
        f"{result.reason} score={result.score:.3f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    debug_path = Path(debug_path)
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_path), debug)


def _score_bbox(bbox: tuple[int, int, int, int], image_size: tuple[int, int], edges: np.ndarray) -> float:
    x, y, bw, bh = bbox
    w, h = image_size
    area_ratio = (bw * bh) / max(1, w * h)
    aspect = bw / max(1, bh)
    cx = (x + bw / 2) / max(1, w)
    cy = (y + bh / 2) / max(1, h)

    area_score = _triangular_score(area_ratio, best=0.35, low=0.05, high=0.75)
    aspect_score = _triangular_score(aspect, best=1.0, low=0.45, high=2.2)
    center_score = 1.0 - min(1.0, ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 / 0.6)
    roi_edges = edges[y : y + bh, x : x + bw]
    edge_density = float(np.count_nonzero(roi_edges)) / max(1, bw * bh)
    edge_score = _triangular_score(edge_density, best=0.08, low=0.01, high=0.25)

    return 0.30 * area_score + 0.25 * aspect_score + 0.25 * center_score + 0.20 * edge_score


def _pad_bbox(bbox: tuple[int, int, int, int], w: int, h: int, pad_ratio: float) -> tuple[int, int, int, int]:
    x, y, bw, bh = bbox
    pad_w = max(int(bw * pad_ratio), int(w * 0.03))
    pad_h = max(int(bh * pad_ratio), int(h * 0.03))
    return (
        max(0, x - pad_w),
        max(0, y - pad_h),
        min(w, x + bw + pad_w),
        min(h, y + bh + pad_h),
    )


def _center_fallback_bbox(w: int, h: int) -> tuple[int, int, int, int]:
    side_w = int(w * 0.72)
    side_h = int(h * 0.72)
    x1 = max(0, (w - side_w) // 2)
    y1 = max(0, (h - side_h) // 2)
    return x1, y1, min(w, x1 + side_w), min(h, y1 + side_h)


def _triangular_score(value: float, best: float, low: float, high: float) -> float:
    if value <= low or value >= high:
        return 0.0
    if value == best:
        return 1.0
    if value < best:
        return (value - low) / max(1e-6, best - low)
    return (high - value) / max(1e-6, high - best)
