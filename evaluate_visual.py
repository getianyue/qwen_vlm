import json
import os
import re
import torch
import cv2
import numpy as np

from PIL import Image
from tqdm import tqdm

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


# =====================================================
# 1. 配置
# =====================================================

BASE_MODEL = "/home/models/Qwen2.5-VL-7B-Instruct"
LORA_MODEL = "/home/outputs/qwen_vl_meter_lora_stage2"

VAL_JSON = "/home/vlm_meter_project/data/val3_split_crop.json"
BASE_DIR = "/home/vlm_meter_project"

VIS_DIR = "vis_results4"
os.makedirs(VIS_DIR, exist_ok=True)


# =====================================================
# 2. 读取数据
# =====================================================

with open(VAL_JSON, "r", encoding="utf-8") as f:
    val_data = json.load(f)


# =====================================================
# 3. processor
# =====================================================

processor = AutoProcessor.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True
)

if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token


# =====================================================
# 4. model
# =====================================================

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, LORA_MODEL)
model.eval()

#model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    #BASE_MODEL,
    #torch_dtype=torch.float16,
    #device_map="auto",
    #trust_remote_code=True
#)

#model.eval()
# =====================================================
# 5. 解析函数
# =====================================================

def parse_output(text):
    if not text:
        return None

    temp_match = re.search(r"温度[:：]\s*(-?\d+)", text)
    hum_match = re.search(r"湿度[:：]\s*(-?\d+)", text)

    if not temp_match or not hum_match:
        return None

    return int(temp_match.group(1)), int(hum_match.group(1))


# =====================================================
# 6. 可视化函数（核心新增）
# =====================================================

def draw_vis(image, gt_t, gt_h, pred_t, pred_h):

    img = np.array(image).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    err_t = abs(gt_t - pred_t)
    err_h = abs(gt_h - pred_h)

    # 误差颜色
    total_err = err_t + err_h
    if total_err <= 5:
        color = (0, 255, 0)
    elif total_err <= 15:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)


    cv2.putText(img, f"GT   : T={gt_t}, H={gt_h}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(img, f"Pred : T={pred_t}, H={pred_h}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(img, f"Err  : T={err_t}, H={err_h}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return img


# =====================================================
# 6. evaluate
# =====================================================

temp_errors = []
hum_errors = []

DEBUG_N = 10
debug_count = 0

print("🚀 Start Evaluation...\n")

for idx, sample in enumerate(tqdm(val_data)):

    # =========================
    # GT
    # =========================
    gt_text = sample["messages"][1]["content"]
    gt = parse_output(gt_text)

    if gt is None:
        continue

    gt_temp, gt_hum = gt

    # =========================
    # image
    # =========================
    image_path = os.path.join(BASE_DIR, sample["image"])

    try:
        image = Image.open(image_path).convert("RGB")
    except:
        continue

    # =========================
    # prompt
    # =========================
    question = "读取图像中机械温湿度计的读数，只输出：温度：xx℃；湿度：yy%"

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
    # inference
    # =========================
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id
        )

    pred_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]

    pred = parse_output(pred_text)

    if pred is None:
        continue

    pred_temp, pred_hum = pred

    # =========================
    # error
    # =========================
    temp_error = abs(pred_temp - gt_temp)
    hum_error = abs(pred_hum - gt_hum)

    temp_errors.append(temp_error)
    hum_errors.append(hum_error)

    # =========================
    # 可视化保存
    # =========================
    vis_img = draw_vis(image, gt_temp, gt_hum, pred_temp, pred_hum)

    save_path = os.path.join(VIS_DIR, f"{idx:05d}.png")
    cv2.imwrite(save_path, vis_img)

    # =========================
    # debug print（前10张）
    # =========================
    if debug_count < DEBUG_N:
        debug_count += 1

        print("\n===================================")
        print("IMAGE:", sample["image"])
        print("-----------------------------------")
        print(f"GT   : T={gt_temp}, H={gt_hum}")
        print(f"PRED : {pred_text}")
        print("-----------------------------------")
        print(f"T_ERROR: {temp_error}")
        print(f"H_ERROR: {hum_error}")
        print("===================================\n")


# =====================================================
# 7. summary
# =====================================================

print("\n================ RESULT ================")

if len(temp_errors) == 0:
    print("❌ No valid samples")
else:
    temp_mae = sum(temp_errors) / len(temp_errors)
    hum_mae = sum(hum_errors) / len(hum_errors)
    joint_mae = (temp_mae + hum_mae) / 2

    print(f"Valid samples : {len(temp_errors)}")
    print(f"Temp MAE      : {temp_mae:.3f}")
    print(f"Hum MAE       : {hum_mae:.3f}")
    print(f"Joint MAE     : {joint_mae:.3f}")

print("=======================================\n")