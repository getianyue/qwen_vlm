import json
import random

# =================================================
# 配置
# =================================================

INPUT_JSON = "/home/vlm_meter_project/data/train2_split_crop.json"
OUTPUT_JSON = "/home/vlm_meter_project/data/sampled.json"

SAMPLE_NUM = 500   # 随机采样数量

# =================================================
# 读取
# =================================================

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

print("total:", len(data))

# =================================================
# 随机采样
# =================================================

sample_num = min(SAMPLE_NUM, len(data))

sampled_data = random.sample(data, sample_num)

# =================================================
# 保存
# =================================================

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(sampled_data, f, ensure_ascii=False, indent=2)

print("sampled:", len(sampled_data))
print("saved to:", OUTPUT_JSON)