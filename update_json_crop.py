import json
import os


# =====================================================
# 路径
# =====================================================

TRAIN_JSON = "/home/vlm_meter_project/data/trains3.json"
#VAL_JSON = "/home/vlm_meter_project/data/val2_split.json"


# =====================================================
# 修改函数
# =====================================================

def update_json(json_path):

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    new_data = []

    for item in data:

        old_path = item["image"]

        # frames → frames_crop
        new_path = old_path.replace("frames3/", "frames3_crop/")

        item["image"] = new_path

        new_data.append(item)

    # 保存
    save_path = json_path.replace(".json", "_crop.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(
            new_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("saved:", save_path)
    print("samples:", len(new_data))


# =====================================================
# 执行
# =====================================================

update_json(TRAIN_JSON)
#update_json(VAL_JSON)

print("done")