from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from peft import PeftModel
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from vlm_meter.data import load_records, sample_answer
from vlm_meter.metrics import MeterReading, compute_metrics, parse_reading
from vlm_meter.prompts import build_user_message
from vlm_meter.runtime import dtype_from_name, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a meter LoRA adapter.")
    parser.add_argument("--val-json", default="data/val_split_crop.json")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--model-path", default="/home/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", default="outputs/qwen_vl_meter_lora")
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

    pairs: list[tuple[MeterReading, MeterReading]] = []
    skipped = 0

    for record in tqdm(records):
        gt = parse_reading(sample_answer(record))
        if gt is None:
            skipped += 1
            continue

        image_path = Path(args.base_dir) / record["image"]
        try:
            image = Image.open(image_path).convert("RGB")
        except OSError:
            skipped += 1
            continue

        pred_text = generate_text(model, processor, image, args.max_new_tokens)
        pred = parse_reading(pred_text)
        if pred is None:
            skipped += 1
            continue
        pairs.append((gt, pred))

    metrics = compute_metrics(pairs, total=len(records))
    print("\n================ RESULT ================")
    print(f"Total samples       : {len(records)}")
    print(f"Valid predictions   : {metrics['valid_samples']}")
    print(f"Skipped samples     : {skipped}")
    print(f"Parse success rate  : {metrics['parse_success_rate']:.3f}")
    if metrics["temp_mae"] is not None:
        print(f"Temperature MAE     : {metrics['temp_mae']:.3f}")
        print(f"Humidity MAE        : {metrics['hum_mae']:.3f}")
        print(f"Joint MAE           : {metrics['joint_mae']:.3f}")
        print(f"Within 1 rate       : {metrics['within_1_rate']:.3f}")
        print(f"Within 2 rate       : {metrics['within_2_rate']:.3f}")
        print(f"Within 5 rate       : {metrics['within_5_rate']:.3f}")
    print("=======================================\n")
    return 0


def generate_text(model, processor, image: Image.Image, max_new_tokens: int) -> str:
    messages = [build_user_message()]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    generated = outputs[:, prompt_len:]
    return processor.batch_decode(generated, skip_special_tokens=True)[0]


if __name__ == "__main__":
    raise SystemExit(main())
