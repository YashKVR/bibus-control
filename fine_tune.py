"""Fine-tune YOLO26n on the cube dataset and export models/cube.pt.

Expects:
  datasets/cube/images/unlabeled + labels/unlabeled   after capture/annotate
or already-split train/val folders.

The script splits unlabeled images into train/val when needed, trains from
yolo26n.pt, and copies the best checkpoint to models/cube.pt for inference.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "datasets" / "cube"
DATA_YAML = DATA_ROOT / "data.yaml"
EXPORT_PATH = ROOT / "models" / "cube.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26n for cube detection.")
    parser.add_argument("--data", type=Path, default=DATA_YAML, help=f"Dataset YAML (default: {DATA_YAML})")
    parser.add_argument("--model", default="yolo26n.pt", help="Base weights (default: yolo26n.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", help="Training device, for example 0 or cpu. Default: auto")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split from unlabeled (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (default: 42)")
    parser.add_argument("--export", type=Path, default=EXPORT_PATH, help=f"Exported weights path (default: {EXPORT_PATH})")
    parser.add_argument("--name", default="cube", help="Ultralytics run name (default: cube)")
    parser.add_argument("--skip-split", action="store_true", help="Do not rebuild train/val from unlabeled")
    return parser.parse_args()


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def clear_split(images_dir: Path, labels_dir: Path) -> None:
    for folder in (images_dir, labels_dir):
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            if path.name == ".gitkeep":
                continue
            if path.is_file():
                path.unlink()


def copy_pair(image: Path, label: Path, images_dir: Path, labels_dir: Path) -> None:
    shutil.copy2(image, images_dir / image.name)
    if label.exists():
        shutil.copy2(label, labels_dir / f"{image.stem}.txt")
    else:
        (labels_dir / f"{image.stem}.txt").write_text("")


def prepare_split(val_ratio: float, seed: int) -> tuple[int, int]:
    unlabeled_images = DATA_ROOT / "images" / "unlabeled"
    unlabeled_labels = DATA_ROOT / "labels" / "unlabeled"
    train_images = DATA_ROOT / "images" / "train"
    train_labels = DATA_ROOT / "labels" / "train"
    val_images = DATA_ROOT / "images" / "val"
    val_labels = DATA_ROOT / "labels" / "val"

    images = list_images(unlabeled_images)
    if not images:
        train_count = len(list_images(train_images))
        val_count = len(list_images(val_images))
        if train_count == 0:
            raise SystemExit(
                f"No images in {unlabeled_images} or {train_images}. "
                "Run capture_images.py and annotate_images.py first."
            )
        return train_count, val_count

    labeled = []
    skipped = 0
    for image in images:
        label = unlabeled_labels / f"{image.stem}.txt"
        if not label.exists():
            skipped += 1
            continue
        text = label.read_text().strip()
        if not text:
            skipped += 1
            continue
        labeled.append((image, label))

    if len(labeled) < 2:
        raise SystemExit(
            f"Need at least 2 annotated images with boxes. Found {len(labeled)}. "
            "Run annotate_images.py and draw a cube box on each image."
        )
    if skipped:
        print(f"Skipping {skipped} unlabeled or empty image(s).")

    rng = random.Random(seed)
    rng.shuffle(labeled)
    val_count = max(1, int(round(len(labeled) * val_ratio)))
    if val_count >= len(labeled):
        val_count = len(labeled) - 1
    val_pairs = labeled[:val_count]
    train_pairs = labeled[val_count:]

    clear_split(train_images, train_labels)
    clear_split(val_images, val_labels)
    for image, label in train_pairs:
        copy_pair(image, label, train_images, train_labels)
    for image, label in val_pairs:
        copy_pair(image, label, val_images, val_labels)
    return len(train_pairs), len(val_pairs)


def main() -> None:
    args = parse_args()
    if not 0 < args.val_ratio < 1:
        raise SystemExit("--val-ratio must be between 0 and 1.")
    if not args.data.exists():
        raise SystemExit(f"Missing dataset config: {args.data}")

    if not args.skip_split:
        train_n, val_n = prepare_split(args.val_ratio, args.seed)
        print(f"Dataset ready: {train_n} train / {val_n} val")
    else:
        train_n = len(list_images(DATA_ROOT / "images" / "train"))
        val_n = len(list_images(DATA_ROOT / "images" / "val"))
        print(f"Using existing split: {train_n} train / {val_n} val")
        if train_n == 0:
            raise SystemExit("Train split is empty. Run without --skip-split.")

    print(f"Fine-tuning {args.model} on {args.data}")
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str((ROOT / "runs" / "detect").resolve()),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device
    results = model.train(**train_kwargs)

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished but {best} was not found.")
    args.export.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.export)
    print(f"Exported {args.export}")
    print("Try it with:")
    print(f"  uv run python obj_det.py --model {args.export} --classes cube")
    print(f"  uv run python vertical_align.py cube --model {args.export}")
    print(f"  uv run python auto_align_vertically.py cube --port /dev/ttyACM0 --model {args.export}")


if __name__ == "__main__":
    main()
