import json
import os
import torch
from PIL import Image
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer
)

from peft import PeftModel


# =====================================================
# 1. 路径
# =====================================================

TRAIN_JSON = "/home/vlm_meter_project/data/train3_split_crop.json"
VAL_JSON = "/home/vlm_meter_project/data/val3_split_crop.json"

MODEL_PATH = "/home/models/Qwen2.5-VL-7B-Instruct"

LORA_PATH = "outputs/qwen_vl_meter_lora"
OUTPUT_DIR = "outputs/qwen_vl_meter_lora_stage2"

BASE_DIR = "/home/vlm_meter_project"


# =====================================================
# 2. load json
# =====================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


train_data = load_json(TRAIN_JSON)
val_data = load_json(VAL_JSON)

print("train:", len(train_data))
print("val:", len(val_data))


# =====================================================
# 3. processor
# =====================================================

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token


# =====================================================
# 4. dataset
# =====================================================

class MeterDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        item = self.data[idx]

        # image
        image = Image.open(
            os.path.join(BASE_DIR, item["image"])
        ).convert("RGB")

        # prompt
        question = (
            "读取机械温湿度计数值。\n"
            "只输出：温度：xx℃；湿度：xx%\n"
            "其中温度范围0-40，湿度范围0-90\n"
        )

        answer = item["messages"][1]["content"]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False
        )

        # =================================================
        # ⭐ 关键修复：不要 truncation / max_length
        # =================================================

        inputs = processor(
            images=image,
            text=text,
            return_tensors="pt"
        )

        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # labels
        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels

        return inputs


train_dataset = MeterDataset(train_data)
val_dataset = MeterDataset(val_data)


# =====================================================
# 5. base model
# =====================================================

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)


# =====================================================
# 6. load LoRA (stage1)
# =====================================================

model = PeftModel.from_pretrained(
    base_model,
    LORA_PATH,
    is_trainable=True
)

model.print_trainable_parameters()


# =====================================================
# 7. training args
# =====================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-6,

    warmup_steps=20,

    lr_scheduler_type="cosine",

    logging_steps=10,

    save_steps=200,

    eval_steps=200,

    do_eval=True,

    save_total_limit=2,

    bf16=True,

    remove_unused_columns=False,

    report_to="none",

    optim="adamw_torch"
)


# =====================================================
# 8. trainer
# =====================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)


# =====================================================
# 9. train
# =====================================================

print("🚀 stage2 training start...")
trainer.train()


# =====================================================
# 10. save
# =====================================================

print("saving...")

model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print("done.")