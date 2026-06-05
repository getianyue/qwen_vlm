from __future__ import annotations

import random

import cv2
import numpy as np


def enhance_meter_image(
    image: np.ndarray,
    rng: random.Random | None = None,
    strength: str = "medium",
    output_size: int = 672,
) -> np.ndarray:
    rng = rng or random.Random()
    image = cv2.resize(image, (output_size, output_size))
    h, w = image.shape[:2]

    levels = {
        "light": (1, 2, 0.12, 0.28),
        "medium": (2, 4, 0.22, 0.45),
        "heavy": (3, 5, 0.32, 0.58),
    }
    glare_min, glare_max, alpha_min, alpha_max = levels.get(strength, levels["medium"])

    enhanced = _jitter_brightness_contrast(image, rng)
    enhanced = _add_glare(enhanced, rng, glare_min, glare_max, alpha_min, alpha_max)
    enhanced = _add_blur_noise(enhanced, rng, strength)
    enhanced = _small_rotation(enhanced, rng)
    return enhanced


def _add_glare(image: np.ndarray, rng: random.Random, glare_min: int, glare_max: int, alpha_min: float, alpha_max: float) -> np.ndarray:
    h, w = image.shape[:2]
    glare = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(rng.randint(glare_min, glare_max)):
        x1 = rng.randint(-w // 2, w)
        y1 = rng.randint(0, h)
        x2 = x1 + rng.randint(w // 2, int(w * 1.5))
        y2 = y1 + rng.randint(-h // 2, h // 2)
        thickness = rng.randint(40, 160)
        cv2.line(glare, (x1, y1), (x2, y2), (255, 255, 255), thickness)

    ksize = rng.choice([31, 51, 71])
    glare = cv2.GaussianBlur(glare, (ksize, ksize), 0)
    alpha = rng.uniform(alpha_min, alpha_max)
    return cv2.addWeighted(glare, alpha, image, 1 - alpha, 0)


def _jitter_brightness_contrast(image: np.ndarray, rng: random.Random) -> np.ndarray:
    alpha = rng.uniform(0.85, 1.20)
    beta = rng.randint(-18, 24)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def _add_blur_noise(image: np.ndarray, rng: random.Random, strength: str) -> np.ndarray:
    out = image
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.35:
        sigma = {"light": 3, "medium": 6, "heavy": 10}.get(strength, 6)
        noise = np.random.normal(0, sigma, out.shape).astype(np.int16)
        out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out


def _small_rotation(image: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() >= 0.4:
        return image
    h, w = image.shape[:2]
    angle = rng.uniform(-4.0, 4.0)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
