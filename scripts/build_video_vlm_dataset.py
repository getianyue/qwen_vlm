import os
import json
import random
import pandas as pd
from pathlib import Path


class VideoVLMBuilder:
    def __init__(self, frames_root, csv_path, output="train.json", sample_k=10):
        self.frames_root = Path(frames_root)
        self.csv_path = csv_path
        self.output = output
        self.sample_k = sample_k

    def load_labels(self):
        df = pd.read_csv(self.csv_path)

        required = {"video", "temperature", "humidity"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must include {required}")

        return df

    def get_frames(self, video_name):
        folder = self.frames_root / video_name

        if not folder.exists():
            print(f"[WARN] missing folder {folder}")
            return []

        imgs = sorted(list(folder.glob("*.png")))
        return imgs

    def build_item(self, img_path, temp, hum):
        return {
            "image": str(img_path),
            "messages": [
                {
                    "role": "user",
                    "content": "<image>\n读取该机械温湿度计的数值"
                },
                {
                    "role": "assistant",
                    "content": f"温度：{temp}℃；湿度：{hum}%"
                }
            ]
        }

    def build(self):
        df = self.load_labels()

        dataset = []
        total_frames = 0

        for _, row in df.iterrows():

            video = row["video"]
            temp = row["temperature"]
            hum = row["humidity"]

            frames = self.get_frames(video)

            if len(frames) == 0:
                continue

            # ⭐ 关键：随机采样，避免冗余
            if len(frames) > self.sample_k:
                frames = random.sample(frames, self.sample_k)

            for f in frames:
                dataset.append(self.build_item(f, temp, hum))
                total_frames += 1

        print(f"[INFO] total samples: {len(dataset)}")

        with open(self.output, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        print(f"[DONE] saved to {self.output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--frames_root", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="train.json")
    parser.add_argument("--k", type=int, default=10)

    args = parser.parse_args()

    builder = VideoVLMBuilder(
        frames_root=args.frames_root,
        csv_path=args.csv,
        output=args.out,
        sample_k=args.k
    )

    builder.build()
