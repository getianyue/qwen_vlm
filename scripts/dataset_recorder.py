#!/usr/bin/env python3

import argparse
import os
import time
from datetime import datetime

import cv2
import numpy as np
import pyorbbecsdk as obb


WIDTH = 1280
HEIGHT = 720
FPS = 30

KEY_START_STOP = ord("s")
KEY_CAPTURE = ord("c")
KEY_QUIT = ord("q")
KEY_ESC = 27


def make_run_dir(base_dir):
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, "dataset_record", run_name)

    video_dir = os.path.join(run_dir, "videos")
    frame_dir = os.path.join(run_dir, "frames")

    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(frame_dir, exist_ok=True)

    return run_dir, video_dir, frame_dir


def open_camera(width, height, fps):
    pipeline = obb.Pipeline()
    config = obb.Config()

    profile_list = pipeline.get_stream_profile_list(
        obb.OBSensorType.COLOR_SENSOR
    )

    color_profile = profile_list.get_video_stream_profile(
        width,
        height,
        obb.OBFormat.BGR,
        fps,
    )

    config.enable_stream(color_profile)

    pipeline.start(config)

    return pipeline


def color_frame_to_bgr(color_frame):
    width = color_frame.get_width()
    height = color_frame.get_height()

    data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)

    expected_size = width * height * 3

    if data.size < expected_size:
        return None

    return data[:expected_size].reshape((height, width, 3)).copy()


def wait_color_frame(pipeline, timeout_ms=1000):
    frames = pipeline.wait_for_frames(timeout_ms)

    if frames is None:
        return None

    color_frame = frames.get_color_frame()

    if color_frame is None:
        return None

    return color_frame_to_bgr(color_frame)


def create_video_writer(video_path, width, height, fps):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        video_path,
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {video_path}")

    return writer


def draw_ui(
    image,
    recording,
    video_index,
    saved_frames,
    current_video_name,
    elapsed,
):
    view = image.copy()

    if recording:
        status_text = "RECORDING"
        color = (0, 0, 255)
    else:
        status_text = "IDLE"
        color = (0, 255, 255)

    cv2.putText(
        view,
        f"Status: {status_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        view,
        f"Video Index: {video_index}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        view,
        f"Frames Saved: {saved_frames}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if current_video_name:
        cv2.putText(
            view,
            f"Current: {current_video_name}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if recording:
        cv2.putText(
            view,
            f"REC Time: {elapsed:.1f}s",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        view,
        "S: Start/Stop Record",
        (20, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        view,
        "C: Save Current Frame",
        (20, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        view,
        "Q/ESC: Quit",
        (20, 340),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return view


def main():
    parser = argparse.ArgumentParser(
        description="Orbbec dataset video recorder"
    )

    parser.add_argument(
        "--save-root",
        default=os.getcwd(),
    )

    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)

    args = parser.parse_args()

    run_dir, video_dir, frame_dir = make_run_dir(
        os.path.abspath(args.save_root)
    )

    print(f"run_dir = {run_dir}")

    pipeline = open_camera(
        args.width,
        args.height,
        args.fps,
    )

    window_name = "orbbec_dataset_recorder"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    recording = False

    writer = None

    video_index = 1
    frame_index = 1

    current_video_name = ""

    record_start_time = 0

    try:
        while True:
            frame_bgr = wait_color_frame(pipeline)

            if frame_bgr is None:
                time.sleep(0.01)
                continue

            # 写视频
            if recording and writer is not None:
                writer.write(frame_bgr)

            # UI显示
            elapsed = 0

            if recording:
                elapsed = time.time() - record_start_time

            view = draw_ui(
                frame_bgr,
                recording,
                video_index,
                frame_index - 1,
                current_video_name,
                elapsed,
            )

            cv2.imshow(window_name, view)

            key = cv2.waitKey(1) & 0xFF

            # 退出
            if key in [KEY_QUIT, KEY_ESC]:
                break

            # 开始/停止录像
            elif key == KEY_START_STOP:

                # 当前没在录制 -> 开始录制
                if not recording:

                    current_video_name = f"video_{video_index:03d}.mp4"

                    video_path = os.path.join(
                        video_dir,
                        current_video_name,
                    )

                    writer = create_video_writer(
                        video_path,
                        args.width,
                        args.height,
                        args.fps,
                    )

                    record_start_time = time.time()

                    recording = True

                    print(f"[START] {video_path}")

                # 当前正在录制 -> 停止录制
                else:

                    recording = False

                    if writer is not None:
                        writer.release()
                        writer = None

                    print(f"[STOP ] video_{video_index:03d}")

                    video_index += 1

            # 手动保存当前帧
            elif key == KEY_CAPTURE:

                frame_name = f"frame_{frame_index:06d}.png"

                frame_path = os.path.join(
                    frame_dir,
                    frame_name,
                )

                ok = cv2.imwrite(frame_path, frame_bgr)

                if ok:
                    print(f"[FRAME] {frame_path}")
                    frame_index += 1

    finally:

        if writer is not None:
            writer.release()

        pipeline.stop()

        cv2.destroyAllWindows()

    print("Exit.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
