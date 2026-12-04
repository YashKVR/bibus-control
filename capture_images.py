"""Capture RealSense color frames for cube fine-tuning.

Images are written to datasets/cube/images/unlabeled/. Annotate them next with
annotate_images.py.

Space saves a frame. q or Esc quits.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2

from obj_det import Camera, connected_usb, list_cameras

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "datasets" / "cube" / "images" / "unlabeled"
WINDOW = "Capture cube images"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture RealSense images for cube training.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"Output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--width", type=int, default=640, help="Color width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Color height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Stream frame rate (default: 30)")
    parser.add_argument("--serial", help="RealSense serial number, if more than one camera is connected")
    parser.add_argument("--list-cameras", action="store_true", help="Print connected RealSense cameras and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_cameras:
        cameras = list_cameras()
        print("\n".join(cameras) if cameras else "No RealSense camera found.")
        return

    usb = connected_usb(args.serial)
    if usb.startswith("2"):
        print(
            f"The D435i is on USB {usb}. Plug it into a USB 3 port with a USB 3 cable "
            "if frames do not appear."
        )

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving frames to {out_dir}")
    print("Space saves a frame. q or Esc quits.")

    camera = Camera(args.width, args.height, args.fps, args.serial)
    saved = 0
    try:
        while True:
            color, _depth = camera.read()
            preview = color.copy()
            cv2.putText(
                preview,
                f"saved {saved}  Space=save  q=quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
                path = out_dir / name
                if not cv2.imwrite(str(path), color):
                    raise SystemExit(f"Could not write {path}")
                saved += 1
                print(f"Saved {path.name}")
    except RuntimeError as exc:
        raise SystemExit(
            f"{exc}\nThe D435i is on USB {usb}. Use a USB 3 port and a USB 3 cable."
        ) from exc
    finally:
        camera.close()
        cv2.destroyAllWindows()

    print(f"Captured {saved} image(s). Next: uv run python annotate_images.py")


if __name__ == "__main__":
    main()
