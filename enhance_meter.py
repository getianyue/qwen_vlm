import cv2
import os
import numpy as np
import random

INPUT_DIR = "/home/vlm_meter_project/frames2_crop"
OUTPUT_DIR = "/home/vlm_meter_project/frames2_enhanced"

os.makedirs(OUTPUT_DIR, exist_ok=True)

count = 0

for root, dirs, files in os.walk(INPUT_DIR):

    for file in files:

        if not file.endswith(".png"):
            continue

        path = os.path.join(root, file)

        img = cv2.imread(path)

        if img is None:
            continue

        # =================================================
        # 1. resize
        # =================================================

        img = cv2.resize(img, (672, 672))

        h, w = img.shape[:2]

        # =================================================
        # 2. 强反光层
        # =================================================

        glare = np.zeros((h, w, 3), dtype=np.uint8)

        # 更大的反光数量
        glare_num = random.randint(2, 4)

        for _ in range(glare_num):

            # 起点
            x1 = random.randint(-w // 2, w)
            y1 = random.randint(0, h)

            # 终点
            x2 = x1 + random.randint(w // 2, int(w * 1.5))
            y2 = y1 + random.randint(-h // 2, h // 2)

            # 更粗反光
            thickness = random.randint(80, 220)

            cv2.line(
                glare,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                thickness
            )

        # =================================================
        # 3. 模糊（减弱一点）
        # =================================================

        ksize = random.choice([31, 51, 71])

        glare = cv2.GaussianBlur(
            glare,
            (ksize, ksize),
            0
        )

        # =================================================
        # 4. 强融合
        # =================================================

        alpha = np.random.uniform(0.30, 0.55)

        enhanced = cv2.addWeighted(
            glare,
            alpha,
            img,
            1 - alpha,
            0
        )

        # =================================================
        # 5. 强局部过曝
        # =================================================

        over_num = random.randint(1, 3)

        for _ in range(over_num):

            cx = random.randint(0, w)
            cy = random.randint(0, h)

            radius = random.randint(60, 180)

            overlay = enhanced.copy()

            cv2.circle(
                overlay,
                (cx, cy),
                radius,
                (255, 255, 255),
                -1
            )

            overlay = cv2.GaussianBlur(
                overlay,
                (51, 51),
                0
            )

            enhanced = cv2.addWeighted(
                overlay,
                random.uniform(0.25, 0.45),
                enhanced,
                1 - random.uniform(0.25, 0.45),
                0
            )

        # =================================================
        # 6. 模拟镜头曝光
        # =================================================

        if random.random() < 0.5:

            gamma = random.uniform(1.2, 1.8)

            table = np.array([
                ((i / 255.0) ** (1.0 / gamma)) * 255
                for i in np.arange(0, 256)
            ]).astype("uint8")

            enhanced = cv2.LUT(enhanced, table)

        # =================================================
        # 7. save
        # =================================================

        save_path = path.replace(
            INPUT_DIR,
            OUTPUT_DIR
        )

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True
        )

        cv2.imwrite(save_path, enhanced)

        count += 1

        print("saved:", save_path)

print("\n===================")
print("enhanced:", count)
print("===================")