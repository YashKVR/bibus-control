"""Annotate captured cube images with bounding boxes.

This is a free local tool that writes Ultralytics YOLO labels. Draw a box with
the mouse. Use it after capture_images.py and before fine_tune.py.

Keys:
  drag mouse  draw a cube box
  n / Space    save and next image
  p           previous image
  d           delete the last box on this image
  c           clear all boxes on this image
  s           save without advancing
  q / Esc     quit

If you prefer CVAT, import the unlabeled images there, export YOLO 1.1 labels,
and place the .txt files under datasets/cube/labels/unlabeled/ with the same
base names as the images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = ROOT / "datasets" / "cube" / "images" / "unlabeled"
DEFAULT_LABELS = ROOT / "datasets" / "cube" / "labels" / "unlabeled"
WINDOW = "Annotate cube"
CLASS_ID = 0
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate cube images for YOLO fine-tuning.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES, help=f"Image folder (default: {DEFAULT_IMAGES})")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help=f"Label folder (default: {DEFAULT_LABELS})")
    return parser.parse_args()


def list_images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def label_path_for(image: Path, labels_dir: Path) -> Path:
    return labels_dir / f"{image.stem}.txt"


def load_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    if not path.exists():
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _cls, x, y, w, h = parts
        boxes.append((float(x), float(y), float(w), float(h)))
    return boxes


def save_boxes(path: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{CLASS_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float]:
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    left = max(0.0, min(width - 1.0, left))
    right = max(0.0, min(width - 1.0, right))
    top = max(0.0, min(height - 1.0, top))
    bottom = max(0.0, min(height - 1.0, bottom))
    box_w = max(1.0, right - left)
    box_h = max(1.0, bottom - top)
    return (
        ((left + right) / 2) / width,
        ((top + bottom) / 2) / height,
        box_w / width,
        box_h / height,
    )


def yolo_to_xyxy(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x1 = int(round((x - w / 2) * width))
    y1 = int(round((y - h / 2) * height))
    x2 = int(round((x + w / 2) * width))
    y2 = int(round((y + h / 2) * height))
    return x1, y1, x2, y2


class Annotator:
    def __init__(self, images: list[Path], labels_dir: Path) -> None:
        self.images = images
        self.labels_dir = labels_dir
        self.index = 0
        self.boxes: list[tuple[float, float, float, float]] = []
        self.drawing = False
        self.start = (0, 0)
        self.current = (0, 0)
        self.image = None
        self._load()

    def _load(self) -> None:
        path = self.images[self.index]
        self.image = cv2.imread(str(path))
        if self.image is None:
            raise SystemExit(f"Could not read {path}")
        self.boxes = load_boxes(label_path_for(path, self.labels_dir))

    def save(self) -> None:
        save_boxes(label_path_for(self.images[self.index], self.labels_dir), self.boxes)

    def next(self) -> bool:
        self.save()
        if self.index >= len(self.images) - 1:
            return False
        self.index += 1
        self._load()
        return True

    def prev(self) -> None:
        self.save()
        if self.index > 0:
            self.index -= 1
            self._load()

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.current = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.current = (x, y)
            height, width = self.image.shape[:2]
            if abs(self.current[0] - self.start[0]) < 4 or abs(self.current[1] - self.start[1]) < 4:
                return
            self.boxes.append(xyxy_to_yolo(*self.start, *self.current, width, height))

    def render(self):
        frame = self.image.copy()
        height, width = frame.shape[:2]
        for box in self.boxes:
            x1, y1, x2, y2 = yolo_to_xyxy(box, width, height)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
            cv2.putText(frame, "cube", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 80), 2)
        if self.drawing:
            cv2.rectangle(frame, self.start, self.current, (40, 180, 255), 1)
        status = f"{self.index + 1}/{len(self.images)}  boxes={len(self.boxes)}  {self.images[self.index].name}"
        cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            frame,
            "drag=box  n/Space=next  p=prev  d=delete  c=clear  s=save  q=quit",
            (12, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        return frame


def main() -> None:
    args = parse_args()
    images_dir = args.images.resolve()
    labels_dir = args.labels.resolve()
    if not images_dir.exists():
        raise SystemExit(f"No image folder at {images_dir}. Run capture_images.py first.")
    images = list_images(images_dir)
    if not images:
        raise SystemExit(f"No images in {images_dir}. Run capture_images.py first.")

    labels_dir.mkdir(parents=True, exist_ok=True)
    annotator = Annotator(images, labels_dir)
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, annotator.on_mouse)
    print(f"Annotating {len(images)} image(s). Labels go to {labels_dir}")

    while True:
        cv2.imshow(WINDOW, annotator.render())
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            annotator.save()
            break
        if key in (ord("n"), ord(" ")):
            if not annotator.next():
                print("Last image saved.")
                break
        elif key == ord("p"):
            annotator.prev()
        elif key == ord("d") and annotator.boxes:
            annotator.boxes.pop()
        elif key == ord("c"):
            annotator.boxes.clear()
        elif key == ord("s"):
            annotator.save()
            print(f"Saved {annotator.images[annotator.index].name}")

    cv2.destroyAllWindows()
    labeled = sum(1 for image in images if label_path_for(image, labels_dir).exists())
    print(f"Labeled {labeled}/{len(images)} image(s). Next: uv run python fine_tune.py")


if __name__ == "__main__":
    main()
