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

from peft import LoraConfig, get_peft_model


# =====================================================
# 1. 路径
# =====================================================

TRAIN_JSON = "/home/vlm_meter_project/data/train2_split_crop.json"
VAL_JSON = "/home/vlm_meter_project/data/val2_split_crop.json"

MODEL_PATH = "/home/models/Qwen2.5-VL-7B-Instruct"
OUTPUT_DIR = "outputs/qwen_vl_meter_lora"
BASE_DIR = "/home/vlm_meter_project"


# =====================================================
# 2. 数据
# =====================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

train_data = load_json(TRAIN_JSON)
val_data = load_json(VAL_JSON)

print("train:", len(train_data))
print("val:", len(val_data))


# =====================================================
# 3. Processor（本地模型）
# =====================================================

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)


# =====================================================
# 4. Dataset（✔ 修复关键：正确VL prompt + label mask）
# =====================================================

# =====================================================
# 4. Dataset（正确监督版本）
# =====================================================

class MeterDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        import os
        from PIL import Image

        item = self.data[idx]

        # =========================
        # 1. image
        # =========================
        image = Image.open(
            os.path.join(BASE_DIR, item["image"])
        ).convert("RGB")

        # =========================
        # 2. prompt（统一）
        # =========================
        question = (
        "读取机械温湿度计数值。\n"
        "只输出：温度：xx℃；湿度：xx%\n"
        "其中温度范围0-40，湿度范围0-90\n"
        )

        # =========================
        # 3. raw label
        # =========================
        raw_answer = item["messages"][1]["content"]

        # =========================
        # 4. 解析 GT（工业级稳健）
        # =========================
        import re

        temp = re.search(r"温度[:：]\s*(-?\d+)", raw_answer)
        hum = re.search(r"湿度[:：]\s*(-?\d+)", raw_answer)

        if temp and hum:
            t = temp.group(1)
            h = hum.group(1)
        else:
            nums = re.findall(r"-?\d+", raw_answer)
            if len(nums) >= 2:
                t, h = nums[0], nums[1]


        answer = f"温度：{t}℃；湿度：{h}%"

        # =========================
        # 5. chat format（关键）
        # =========================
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

        # =========================
        # 6. tokenizer + processor
        # =========================
        text = processor.apply_chat_template(
            messages,
            tokenize=False
        )

        inputs = processor(
            images=image,
            text=text,
            return_tensors="pt"
        )

        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # =========================
        # 7. labels（工业标准 mask）
        # =========================
        labels = inputs["input_ids"].clone()

        # padding ignore
        labels[labels == processor.tokenizer.pad_token_id] = -100

        # =========================
        # 8. mask user（关键）
        # =========================
        assistant_text = answer

        assistant_ids = processor.tokenizer(
            assistant_text,
            add_special_tokens=False
        )["input_ids"]

        labels[:] = -100
        labels[-len(assistant_ids):] = inputs["input_ids"][-len(assistant_ids):]

        inputs["labels"] = labels

        return inputs


train_dataset = MeterDataset(train_data)
val_dataset = MeterDataset(val_data)


# =====================================================
# 5. 模型加载（✔ 本地路径）
# =====================================================

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,   # ✔ A100推荐bf16
    device_map="auto",
    trust_remote_code=True
)


# =====================================================
# 6. LoRA（✔ 7B推荐配置）
# =====================================================

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.03,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# =====================================================
# 7. 训练参数（✔ A100稳定版）
# =====================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=6,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=3e-5,

    warmup_steps=30,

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
# 8. Trainer
# =====================================================

trainer = Trainer( 
    model=model, 
    args=training_args, 
    train_dataset=train_dataset, 
    eval_dataset=val_dataset 
    )


# =====================================================
# 9. 开始训练
# =====================================================

print("🚀 start training...")
trainer.train()


# =====================================================
# 10. 保存
# =====================================================

print("saving...")

model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print("done.")