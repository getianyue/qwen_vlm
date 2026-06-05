import cv2
import os
import numpy as np


INPUT_DIR = "/home/vlm_meter_project/frames"
OUTPUT_DIR = "/home/vlm_meter_project/debug_roi"

os.makedirs(OUTPUT_DIR, exist_ok=True)

count = 0
MAX_DEBUG = 100


for root, dirs, files in os.walk(INPUT_DIR):

    for file in files:

        if not file.endswith(".png"):
            continue

        path = os.path.join(root, file)

        img = cv2.imread(path)

        if img is None:
            continue

        h, w = img.shape[:2]

        # =========================================
        # gray
        # =========================================

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(gray, (5,5), 0)

        # =========================================
        # edge
        # =========================================

        edges = cv2.Canny(blur, 50, 150)

        kernel = np.ones((5,5), np.uint8)

        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)

        # =========================================
        # contours
        # =========================================

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            continue

        contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(contour)

        if area < 10000:
            continue

        # =========================================
        # bbox
        # =========================================

        x, y, bw, bh = cv2.boundingRect(contour)

        pad_w = int(bw * 0.25)
        pad_h = int(bh * 0.25)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)

        x2 = min(w, x + bw + pad_w)
        y2 = min(h, y + bh + pad_h)

        # =========================================
        # draw bbox
        # =========================================

        debug_img = img.copy()

        cv2.rectangle(
            debug_img,
            (x1, y1),
            (x2, y2),
            (0,255,0),
            3
        )

        # =========================================
        # 保存
        # =========================================

        rel_path = os.path.relpath(path, INPUT_DIR)

        save_path = os.path.join(OUTPUT_DIR, rel_path)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        cv2.imwrite(save_path, debug_img)

        count += 1

        print("saved:", save_path)

        if count >= MAX_DEBUG:
            break

    if count >= MAX_DEBUG:
        break


print("\n===================")
print("debug saved:", count)
print("===================")