# bibus-control

Control a telescopic column and a RealSense D435i. The column motor takes single-character serial commands (`U` up, `D` down, `S` stop) at 115200 baud. Object scripts use YOLOv8 on the color image and read distance from the aligned depth image.

## Install

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
```

The first camera run downloads `yolov8n.pt`. Detection uses the GPU when CUDA is available.

Plug the D435i into a USB 3 port with a USB 3 cable. The column controller is usually `/dev/ttyACM0` or `/dev/ttyUSB0`. Your user needs to be in the `dialout` group to open that port.

## Run

### Auto vertical align

`auto_align_vertically.py` drives the column and centers one object in the camera. If several instances are visible, it keeps the closer one. Equal distances are broken by confidence.

With the object in view, the column moves up when it is above the white center line and down when it is below. It holds when the view says **ALIGNED**. With no object, it sweeps up and down until the object appears. A limit switch is recognized only after the picture was moving and its vertical shift then stays at zero.

```bash
uv run python auto_align_vertically.py bottle --port /dev/ttyACM0
```

Press **q**, **Esc**, or **Ctrl+C** to stop the motor.

```bash
uv run python auto_align_vertically.py --list-ports
uv run python auto_align_vertically.py --list-cameras
```

`--tolerance` is the alignment band in pixels (default 40). `--still-frames` is how many stopped shift readings are required before reversing (default 8).

### Vertical alignment check

`vertical_align.py` only displays alignment. It does not move the column. **ALIGNED** means the chosen object's center is on the horizontal midline.

```bash
uv run python vertical_align.py bottle
```

Press **q** or **Esc** to quit. Raise or lower the column until the center sits on the white line.

### Object detection

`obj_det.py` draws every detection with its class, confidence, and median depth.

```bash
uv run python obj_det.py
uv run python obj_det.py --classes person bottle
uv run python obj_det.py --list-cameras
```

Press **q** or **Esc** to quit.

### Manual column control

`main.py` opens a window for the telescopic column. Hold **Up** to raise it and **Down** to lower it. Release the key to stop. **Esc** or **Ctrl+C** quits and stops the motor.

```bash
uv run python main.py --port /dev/ttyACM0
uv run python main.py --list-ports
```
