"""Check vertical alignment of one object with the RealSense D435i.

Only the named class is considered. If several instances are visible, the
closer one is kept, and equal distances are broken by confidence. The view
shows ALIGNED when that object's center lies on the horizontal midline of
the image, which is the camera's vertical center. Otherwise it shows
NOT ALIGNED.

Raise or lower the column until the center sits on the white line.

Press q or Esc to quit.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from obj_det import Camera, connected_usb, distance_m, list_cameras, resolve_device
from ultralytics import YOLO

WINDOW = "Vertical alignment"


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    xyxy: list[float]
    distance_m: float | None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2


def select_target(detections: list[Detection]) -> Detection | None:
    """Keep the closest detection. Ties go to the higher confidence."""
    if not detections:
        return None
    return min(
        detections,
        key=lambda item: (
            item.distance_m is None,
            item.distance_m if item.distance_m is not None else 0.0,
            -item.confidence,
        ),
    )


def is_vertically_aligned(center_y: float, image_height: int, tolerance_px: float) -> bool:
    return abs(center_y - image_height / 2) <= tolerance_px


def detections_of(
    result,
    names: dict[int, str],
    target_name: str,
    depth: np.ndarray,
    depth_scale: float,
) -> list[Detection]:
    found: list[Detection] = []
    for box in result.boxes:
        name = names[int(box.cls)]
        if name.lower() != target_name:
            continue
        xyxy = box.xyxy[0].tolist()
        found.append(
            Detection(
                name=name,
                confidence=float(box.conf),
                xyxy=xyxy,
                distance_m=distance_m(depth, depth_scale, xyxy),
            )
        )
    return found


def draw_view(
    image: np.ndarray,
    target: Detection | None,
    seen: int,
    tolerance_px: float,
) -> None:
    height, width = image.shape[:2]
    midline = height // 2
    cv2.line(image, (0, midline), (width, midline), (255, 255, 255), 1)

    aligned = False
    detail = "object not found"
    if target is not None:
        x1, y1, x2, y2 = (int(round(value)) for value in target.xyxy)
        center_x, center_y = target.center
        aligned = is_vertically_aligned(center_y, height, tolerance_px)
        color = (50, 180, 70) if aligned else (40, 40, 210)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        point = (int(round(center_x)), int(round(center_y)))
        cv2.circle(image, point, 6, color, -1)
        cv2.line(image, point, (point[0], midline), color, 2)
        offset = center_y - midline
        distance = f"{target.distance_m:.2f} m" if target.distance_m is not None else "no depth"
        place = "on center" if aligned else ("below center" if offset > 0 else "above center")
        detail = (
            f"{target.name} {target.confidence:.0%}  {distance}  "
            f"{place}  {offset:+.0f} px  ({seen} seen)"
        )

    label = "ALIGNED" if aligned else "NOT ALIGNED"
    banner = (40, 150, 60) if aligned else (30, 30, 190)
    cv2.rectangle(image, (0, 0), (width, 64), banner, -1)
    cv2.putText(image, label, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, detail, (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check vertical alignment of one object in the D435i view.")
    parser.add_argument("object", nargs="?", help="Class name to align with, for example bottle")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model weights (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (default: 0.4)")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=40,
        help="Vertical alignment tolerance in pixels around the image midline (default: 40)",
    )
    parser.add_argument("--width", type=int, default=640, help="Color and depth width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Color and depth height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Stream frame rate (default: 30)")
    parser.add_argument("--device", help="Inference device, for example cuda:0 or cpu. Default: GPU if available")
    parser.add_argument("--serial", help="RealSense serial number, if more than one camera is connected")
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
    if not args.object:
        raise SystemExit("Name the object to align with, for example: uv run python vertical_align.py bottle")

    target_name = args.object.lower()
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
    known = {str(name).lower() for name in model.names.values()}
    if target_name not in known:
        raise SystemExit(f"'{args.object}' is not a class in {args.model}.")

    try:
        camera = Camera(args.width, args.height, args.fps, args.serial)
    except RuntimeError as exc:
        raise SystemExit(f"Could not open the RealSense camera: {exc}") from exc

    print(
        f"Aligning with '{args.object}'. Move the column until the object center is on the white line. "
        "Press q or Esc to quit."
    )
    previous = time.perf_counter()
    try:
        while True:
            color, depth = camera.read()
            result = model.predict(color, conf=args.conf, device=device, verbose=False)[0]
            found = detections_of(result, model.names, target_name, depth, camera.depth_scale)
            target = select_target(found)
            draw_view(color, target, len(found), args.tolerance)

            now = time.perf_counter()
            fps = 1.0 / max(now - previous, 1e-6)
            previous = now
            cv2.putText(
                color,
                f"{fps:.0f} fps",
                (color.shape[1] - 110, 46),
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
