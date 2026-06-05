import cv2
import os
import numpy as np

INPUT_DIR = "/home/vlm_meter_project/frames3"
OUTPUT_DIR = "/home/vlm_meter_project/frames3_crop"

os.makedirs(OUTPUT_DIR, exist_ok=True)

count_total = 0
count_saved = 0

for root, dirs, files in os.walk(INPUT_DIR):

    for file in files:

        if not file.endswith(".png"):
            continue

        count_total += 1

        path = os.path.join(root, file)
        img = cv2.imread(path)

        if img is None:
            continue

        h, w = img.shape[:2]

        # =================================================
        # 1. gray + blur（稳定边缘）
        # =================================================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 1.5)

        # =================================================
        # 2. edge（稍微增强稳定性）
        # =================================================
        edges = cv2.Canny(blur, 40, 120)

        # =================================================
        # 3. morphology（轻一点，避免过度破坏结构）
        # =================================================
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)

        # =================================================
        # 4. contours
        # =================================================
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            continue

        # =================================================
        # 5. 选择“更稳”的轮廓策略（改进点）
        # =================================================
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)

        # ❗避免误检噪声
        if area < 8000:
            continue

        # =================================================
        # 6. bounding box
        # =================================================
        x, y, bw, bh = cv2.boundingRect(contour)

        # =================================================
        # 7. ⭐关键改进：强制扩大 ROI（防裁表盘）
        # =================================================
        scale = 0.35  # 比你原来的25%更安全

        pad_w = int(bw * scale)
        pad_h = int(bh * scale)

        # 👉 额外安全边界（非常重要）
        pad_w = max(pad_w, int(w * 0.05))
        pad_h = max(pad_h, int(h * 0.05))

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(w, x + bw + pad_w)
        y2 = min(h, y + bh + pad_h)

        # =================================================
        # 8. fallback safety check（防空裁剪）
        # =================================================
        if x2 - x1 < 50 or y2 - y1 < 50:
            continue

        crop = img[y1:y2, x1:x2]

        # =================================================
        # 9. save
        # =================================================
        save_path = path.replace(INPUT_DIR, OUTPUT_DIR)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        cv2.imwrite(save_path, crop)

        count_saved += 1
        print("saved:", save_path)

print("\n===================")
print("total :", count_total)
print("saved :", count_saved)
print("===================")