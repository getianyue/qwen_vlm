from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from evaluate import generate_text
from vlm_meter.data import load_records, sample_answer
from vlm_meter.metrics import MeterReading, compute_metrics, parse_reading
from vlm_meter.runtime import dtype_from_name, set_seed

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and save visual error cases.")
    parser.add_argument("--val-json", default="data/val3_split_crop.json")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--model-path", default="/home/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", default="outputs/qwen_vl_meter_lora_stage2")
    parser.add_argument("--vis-dir", default="vis_results")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="fp16")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    records = load_records(args.val_json)
    if args.limit:
        records = records[: args.limit]

    vis_dir = Path(args.vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype_from_name(args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, args.lora_path)
    model.eval()

    results = []
    pairs: list[tuple[MeterReading, MeterReading]] = []

    for idx, record in enumerate(tqdm(records)):
        gt = parse_reading(sample_answer(record))
        if gt is None:
            continue

        image_path = Path(args.base_dir) / record["image"]
        try:
            image = Image.open(image_path).convert("RGB")
        except OSError:
            continue

        pred_text = generate_text(model, processor, image, args.max_new_tokens)
        pred = parse_reading(pred_text)
        if pred is None:
            continue

        temp_error = abs(pred.temperature - gt.temperature)
        hum_error = abs(pred.humidity - gt.humidity)
        total_error = temp_error + hum_error
        pairs.append((gt, pred))
        results.append((total_error, idx, image, gt, pred, pred_text))

    for rank, (total_error, idx, image, gt, pred, pred_text) in enumerate(sorted(results, reverse=True)):
        vis = draw_vis(image, gt, pred, pred_text)
        cv2.imwrite(str(vis_dir / f"err_{total_error:03d}_{rank:04d}_{idx:05d}.png"), vis)

    metrics = compute_metrics(pairs, total=len(records))
    print("valid samples:", metrics["valid_samples"])
    print("parse success rate:", f"{metrics['parse_success_rate']:.3f}")
    if metrics["joint_mae"] is not None:
        print("joint mae:", f"{metrics['joint_mae']:.3f}")
    print("saved visual results to:", vis_dir)
    return 0


def draw_vis(image: Image.Image, gt: MeterReading, pred: MeterReading, pred_text: str) -> np.ndarray:
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    err_t = abs(gt.temperature - pred.temperature)
    err_h = abs(gt.humidity - pred.humidity)
    total_err = err_t + err_h
    color = (0, 255, 0) if total_err <= 5 else (0, 255, 255) if total_err <= 15 else (0, 0, 255)
    lines = [
        f"GT   : T={gt.temperature}, H={gt.humidity}",
        f"Pred : T={pred.temperature}, H={pred.humidity}",
        f"Err  : T={err_t}, H={err_h}",
        f"Text : {pred_text[:48]}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color if i == 2 else (255, 255, 255), 2)
    return img


if __name__ == "__main__":
    raise SystemExit(main())
