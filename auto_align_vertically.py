"""Drive the telescopic column until one object is vertically aligned.

Detection and the aligned / not-aligned decision come from vertical_align.py.
Up, down, and stop come from main.py. Alignment ignores the ends of travel:
the column runs until the object center is on the image midline.

When the object leaves the view, the column keeps sweeping until it appears
again. The top or bottom switch is recognized only after the view has been
moving and its vertical shift then falls to zero. Press q, Esc, or Ctrl+C
to stop.
"""

from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np
import serial

from main import Column, list_serial_ports, resolve_port
from obj_det import Camera, connected_usb, list_cameras, resolve_device
from ultralytics import YOLO
from vertical_align import detections_of, draw_view, is_vertically_aligned, select_target

WINDOW = "Auto vertical align"


def desired_motion(target, image_height: int, tolerance_px: float) -> str:
    """Up when the object is above center, down when it is below, stop when aligned."""
    offset = target.center[1] - (image_height / 2)
    if abs(offset) <= tolerance_px:
        return "STOPPED"
    if offset < 0:
        return "UP"
    return "DOWN"


SAMPLE = (320, 240)


def _motion_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(image, SAMPLE), cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


class SearchStall:
    """Detect a limit switch from the vertical shift of the camera image."""

    def __init__(self, still_frames: int, gap: int = 50, motion_pixels: float = 0.6) -> None:
        self.still_frames = still_frames
        self.gap = gap
        self.motion_pixels = motion_pixels
        self.last_shift = 0.0
        self._frames: deque[np.ndarray] = deque(maxlen=gap + 1)
        self._window = cv2.createHanningWindow(SAMPLE, cv2.CV_32F)
        self._saw_motion = False
        self._still = 0
        self._stuck = 0

    def reset(self) -> None:
        self._frames.clear()
        self._saw_motion = False
        self._still = 0
        self._stuck = 0
        self.last_shift = 0.0

    def observe(self, frame: np.ndarray) -> bool:
        self._frames.append(_motion_gray(frame))
        if len(self._frames) <= self.gap:
            return False
        (_dx, dy), response = cv2.phaseCorrelate(self._frames[0], self._frames[-1], self._window)
        shift = abs(float(dy))
        self.last_shift = shift
        if response < 0.02:
            return False
        if shift >= self.motion_pixels:
            self._saw_motion = True
            self._still = 0
            self._stuck = 0
            return False
        if self._saw_motion:
            self._still += 1
            return self._still >= self.still_frames
        self._stuck += 1
        return self._stuck >= self.still_frames * 4


def advance_search(stage: str, stalled: bool) -> str:
    """Keep sweeping. A stall reverses direction instead of ending the search."""
    if not stalled:
        return stage
    return "down" if stage == "up" else "up"


def search_command(stage: str) -> str:
    if stage == "up":
        return "UP"
    if stage == "down":
        return "DOWN"
    return "STOPPED"


def phase_text(target, image_height: int, tolerance_px: float, stage: str) -> str:
    if target is not None:
        if is_vertically_aligned(target.center[1], image_height, tolerance_px):
            return "holding alignment"
        return "driving to center"
    if stage == "up":
        return "no object, driving up"
    if stage == "down":
        return "no object, driving down"
    return "object not found"


def send(column: Column, motion: str) -> None:
    if motion == "UP":
        column.up()
    elif motion == "DOWN":
        column.down()
    else:
        column.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatically align the column camera with one object.")
    parser.add_argument("object", nargs="?", help="Class name to align with, for example bottle")
    parser.add_argument("--port", help="Serial port of the column controller, for example /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--reset-delay", type=float, default=2.0, help="Seconds to wait after opening the serial port")
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics model weights (default: yolo26n.pt)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (default: 0.4)")
    parser.add_argument("--tolerance", type=float, default=40, help="Alignment band in pixels (default: 40)")
    parser.add_argument(
        "--still-frames",
        type=int,
        default=8,
        help="Stopped shift readings required before reversing at a limit switch (default: 8)",
    )
    parser.add_argument(
        "--miss-frames",
        type=int,
        default=5,
        help="Frames without the object before the search starts (default: 5)",
    )
    parser.add_argument("--width", type=int, default=640, help="Color and depth width (default: 640)")
    parser.add_argument("--height-px", dest="image_height", type=int, default=480, help="Color and depth height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Stream frame rate (default: 30)")
    parser.add_argument("--device", help="Inference device, for example cuda:0 or cpu. Default: GPU if available")
    parser.add_argument("--serial", help="RealSense serial number, if more than one camera is connected")
    parser.add_argument("--list-ports", action="store_true", help="Print serial ports and exit")
    parser.add_argument("--list-cameras", action="store_true", help="Print connected RealSense cameras and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_ports:
        ports = list_serial_ports()
        print("\n".join(ports) if ports else "No serial ports found.")
        return
    if args.list_cameras:
        cameras = list_cameras()
        print("\n".join(cameras) if cameras else "No RealSense camera found.")
        return
    if not args.object:
        raise SystemExit("Name the object to align with, for example: uv run python auto_align_vertically.py bottle --port /dev/ttyACM0")
    if args.still_frames < 2:
        raise SystemExit("--still-frames must be at least 2.")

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

    port = resolve_port(args.port)
    print(f"Opening {port}. With no object, the column rises until the image stops, then lowers. q, Esc, or Ctrl+C stops it.")
    column: Column | None = None
    camera: Camera | None = None
    try:
        column = Column(port, args.baud, args.reset_delay)
        camera = Camera(args.width, args.image_height, args.fps, args.serial)
        stall = SearchStall(args.still_frames)
        stage = "up"
        missing = 0
        previous = time.perf_counter()
        while True:
            color, depth = camera.read()
            result = model.predict(color, conf=args.conf, device=device, verbose=False)[0]
            found = detections_of(result, model.names, target_name, depth, camera.depth_scale)
            target = select_target(found)
            if target is not None:
                missing = 0
                stage = "up"
                stall.reset()
                command = desired_motion(target, color.shape[0], args.tolerance)
            else:
                missing += 1
                if missing < args.miss_frames:
                    stall.reset()
                    command = "STOPPED"
                elif stall.observe(color):
                    stage = advance_search(stage, True)
                    stall.reset()
                    command = search_command(stage)
                else:
                    command = search_command(stage)
            send(column, command)

            if target is not None:
                status = phase_text(target, color.shape[0], args.tolerance, stage)
            elif missing < args.miss_frames:
                status = "object lost"
            else:
                status = f"{phase_text(None, color.shape[0], args.tolerance, stage)}  shift {stall.last_shift:.1f}"
            draw_view(color, target, len(found), args.tolerance)
            cv2.putText(
                color,
                status,
                (16, 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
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
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        raise SystemExit(
            f"{exc}\nThe D435i is on USB {usb}. Use a USB 3 port and a USB 3 cable."
        ) from exc
    except serial.SerialException as exc:
        raise SystemExit(
            f"Could not open {port}: {exc}\nCheck the port name and that your user is in the dialout group."
        ) from exc
    finally:
        if column is not None:
            column.close()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
