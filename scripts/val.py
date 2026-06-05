import json
import random

with open("/home/vlm_meter_project/data/trains3_crop.json", "r", encoding="utf-8") as f:
    data = json.load(f)

random.shuffle(data)

split = int(len(data) * 0.8)

train = data[:split]
val = data[split:]

with open("train3_split_crop.json", "w") as f:
    json.dump(train, f, ensure_ascii=False, indent=2)

with open("val3_split_crop.json", "w") as f:
    json.dump(val, f, ensure_ascii=False, indent=2)

print(len(train), len(val))
