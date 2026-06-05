from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments

from vlm_meter.data import load_records, validate_records
from vlm_meter.runtime import dtype_from_name, load_config, save_run_config, set_seed
from vlm_meter.torch_dataset import MeterDataset


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="")
    config_args, _ = config_parser.parse_known_args()

    parser = argparse.ArgumentParser(
        description="Train Qwen2.5-VL LoRA for meter reading.",
        parents=[config_parser],
    )
    parser.add_argument("--train-json", default="data/train2_split_crop.json")
    parser.add_argument("--val-json", default="data/val2_split_crop.json")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--model-path", default="/home/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-dir", default="outputs/qwen_vl_meter_lora")
    parser.add_argument("--epochs", type=float, default=6)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.03)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    if config_args.config:
        parser.set_defaults(**load_config(config_args.config))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    train_records = load_records(args.train_json)
    val_records = load_records(args.val_json)
    if args.limit_train:
        train_records = train_records[: args.limit_train]
    if args.limit_val:
        val_records = val_records[: args.limit_val]

    train_report = validate_records(train_records, args.base_dir)
    val_report = validate_records(val_records, args.base_dir)
    print("train validation:", train_report["total"], "samples,", train_report["parsed"], "parsed")
    print("val validation:", val_report["total"], "samples,", val_report["parsed"], "parsed")

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    train_dataset = MeterDataset(train_records, args.base_dir, processor)
    val_dataset = MeterDataset(val_records, args.base_dir, processor)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype_from_name(args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        do_eval=True,
        save_total_limit=2,
        bf16=args.dtype == "bf16",
        fp16=args.dtype == "fp16",
        remove_unused_columns=False,
        report_to="none",
        optim="adamw_torch",
    )

    save_run_config(args.output_dir, {"args": vars(args), "train_validation": train_report, "val_validation": val_report})

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    print("start training...")
    trainer.train()

    print("saving...")
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
