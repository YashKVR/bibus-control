"""Detect objects with an Intel RealSense D435i.

The color image is passed to YOLO26. Each box is labeled with the class,
confidence, and the median depth inside the box.

Press q or Esc to quit.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

WINDOW = "D435i object detection"


class Camera:
    def __init__(self, width: int, height: int, fps: int, serial: str | None) -> None:
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(config)
        device = profile.get_device()
        self.depth_scale = device.first_depth_sensor().get_depth_scale()
        self.usb = device.get_info(rs.camera_info.usb_type_descriptor)
        self.align = rs.align(rs.stream.color)

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        frames = self.align.process(self.pipeline.wait_for_frames(timeout_ms=5000))
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("RealSense frame did not include both color and depth.")
        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())
        return color, depth

    def close(self) -> None:
        self.pipeline.stop()


def list_cameras() -> list[str]:
    lines = []
    for device in rs.context().query_devices():
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        usb = device.get_info(rs.camera_info.usb_type_descriptor)
        lines.append(f"{serial}\t{name}\tUSB {usb}")
    return lines


def distance_m(depth: np.ndarray, depth_scale: float, xyxy: list[float]) -> float | None:
    """Median depth, in meters, of the central part of a detection box."""
    height, width = depth.shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < 4 or box_h < 4:
        return None

    roi = depth[y1 + box_h // 4 : y2 - box_h // 4, x1 + box_w // 4 : x2 - box_w // 4]
    valid = roi[roi > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid)) * depth_scale


def draw_box(image: np.ndarray, xyxy: list[float], text: str) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 80), 2)
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(0, y1 - text_h - baseline - 4)
    cv2.rectangle(image, (x1, top), (x1 + text_w + 6, top + text_h + baseline + 4), (0, 220, 80), -1)
    cv2.putText(
        image,
        text,
        (x1 + 3, top + text_h + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def connected_usb(serial: str | None) -> str:
    for device in rs.context().query_devices():
        device_serial = device.get_info(rs.camera_info.serial_number)
        if serial and device_serial != serial:
            continue
        return device.get_info(rs.camera_info.usb_type_descriptor)
    if serial:
        raise SystemExit(f"No RealSense camera with serial {serial}.")
    raise SystemExit("No RealSense camera found.")


def resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect objects with a RealSense D435i.")
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics model weights (default: yolo26n.pt)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (default: 0.4)")
    parser.add_argument("--width", type=int, default=640, help="Color and depth width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Color and depth height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Stream frame rate (default: 30)")
    parser.add_argument("--device", help="Inference device, for example cuda:0 or cpu. Default: GPU if available")
    parser.add_argument("--serial", help="RealSense serial number, if more than one camera is connected")
    parser.add_argument(
        "--classes",
        nargs="*",
        help="Only show these class names, for example: --classes person bottle",
    )
    parser.add_argument("--list-cameras", action="store_true", help="Print connected RealSense cameras and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_cameras:
        cameras = list_cameras()
        if not cameras:
            raise SystemExit("No RealSense camera found.")
        print("\n".join(cameras))
        return

    allowed = {name.lower() for name in args.classes} if args.classes else None
    usb = connected_usb(args.serial)
    if usb.startswith("2"):
        print(
            f"The D435i is on USB {usb}. Plug it into a USB 3 port with a USB 3 cable "
            "if frames do not appear."
        )

    device = resolve_device(args.device)
    print(f"Loading {args.model} on {device}.")
    model = YOLO(args.model)
    model.to(device)

    try:
        camera = Camera(args.width, args.height, args.fps, args.serial)
    except RuntimeError as exc:
        raise SystemExit(f"Could not open the RealSense camera: {exc}") from exc

    print(f"Camera USB {camera.usb}. Hold the detection window in focus. Press q or Esc to quit.")
    previous = time.perf_counter()
    try:
        while True:
            color, depth = camera.read()
            results = model.predict(color, conf=args.conf, device=device, verbose=False)
            for box in results[0].boxes:
                class_id = int(box.cls)
                name = model.names[class_id]
                if allowed is not None and name.lower() not in allowed:
                    continue
                xyxy = box.xyxy[0].tolist()
                meters = distance_m(depth, camera.depth_scale, xyxy)
                distance = f"{meters:.2f} m" if meters is not None else "no depth"
                draw_box(color, xyxy, f"{name} {float(box.conf):.0%}  {distance}")

            now = time.perf_counter()
            fps = 1.0 / max(now - previous, 1e-6)
            previous = now
            cv2.putText(
                color,
                f"{fps:.0f} fps",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, color)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except RuntimeError as exc:
        raise SystemExit(
            f"{exc}\nThe D435i is on USB {camera.usb}. Use a USB 3 port and a USB 3 cable."
        ) from exc
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
