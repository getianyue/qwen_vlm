import json
import os
import re
import torch

from PIL import Image
from tqdm import tqdm

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


# =====================================================
# 1. 路径配置（必须与你训练一致）
# =====================================================

BASE_MODEL = "/home/models/Qwen2.5-VL-7B-Instruct"
LORA_MODEL = "outputs/qwen_vl_meter_lora"

VAL_JSON = "/home/vlm_meter_project/data/val_split.json"
BASE_DIR = "/home/vlm_meter_project"


# =====================================================
# 2. 读取数据
# =====================================================

with open(VAL_JSON, "r", encoding="utf-8") as f:
    val_data = json.load(f)


# =====================================================
# 3. 加载 processor
# =====================================================

processor = AutoProcessor.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True
)

if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token


# =====================================================
# 4. 加载模型 + LoRA
# =====================================================

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(
    base_model,
    LORA_MODEL
)

model.eval()


# =====================================================
# 5. 解析函数（最稳版本）
# =====================================================

def parse_output(text):
    if text is None:
        return None

    nums = re.findall(r"\d+", text)

    if len(nums) < 2:
        return None

    return int(nums[0]), int(nums[1])


# =====================================================
# 6. 推理评估
# =====================================================

temp_errors = []
hum_errors = []

print("🚀 start evaluation...")

for sample in tqdm(val_data):

    # ✔ 图片路径（和训练一致）
    image_path = os.path.join(BASE_DIR, sample["image"])

    # =========================
    # GT解析（与你训练格式一致）
    # =========================
    gt_text = sample["messages"][1]["content"]
    gt = parse_output(gt_text)

    if gt is None:
        continue

    gt_temp, gt_hum = gt

    # =========================
    # 图像加载
    # =========================
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print("bad image:", image_path)
        continue

    # =========================
    # prompt（必须和训练一致）
    # =========================
    question = "读取图像中机械温湿度计的温度和湿度，只输出数值，例如：T=25,H=60"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question}
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt"
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # =========================
    # generate
    # =========================
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id
        )

    pred_text = processor.batch_decode(
        outputs,
        skip_special_tokens=True
    )[0]

    # =========================
    # 预测解析
    # =========================
    pred = parse_output(pred_text)

    # 🔥 debug（建议保留前10条）
    # print("GT:", gt_text)
    # print("PRED:", pred_text)

    if pred is None:
        continue

    pred_temp, pred_hum = pred

    temp_errors.append(abs(pred_temp - gt_temp))
    hum_errors.append(abs(pred_hum - gt_hum))


# =====================================================
# 7. 结果输出
# =====================================================

print("\n================ RESULT ================")

if len(temp_errors) == 0:
    print("❌ No valid samples (still parsing mismatch)")
else:
    temp_mae = sum(temp_errors) / len(temp_errors)
    hum_mae = sum(hum_errors) / len(hum_errors)
    joint_mae = (temp_mae + hum_mae) / 2

    print(f"Temperature MAE: {temp_mae:.3f}")
    print(f"Humidity MAE: {hum_mae:.3f}")
    print(f"Joint MAE: {joint_mae:.3f}")

print("=======================================\n")