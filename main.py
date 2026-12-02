"""Jog the column motor from the keyboard.

The Arduino sketch listens at 115200 baud for one character:
  U  drive the column upward
  D  drive the column downward
  S  stop

Hold Up to raise the column and Down to lower it. Releasing the key sends S.
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import threading
import time
import tty

import serial
from serial.tools import list_ports

UP = b"U"
DOWN = b"D"
STOP = b"S"


class Column:
    def __init__(self, port: str, baud: int, reset_delay: float) -> None:
        self._ser = serial.Serial(port, baud, timeout=0.1)
        self._lock = threading.Lock()
        self._state: str | None = None
        if reset_delay > 0:
            time.sleep(reset_delay)
        self.stop()

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._ser.close()

    def _send(self, command: bytes, state: str) -> None:
        with self._lock:
            if self._state == state:
                return
            self._ser.write(command)
            self._ser.flush()
            self._state = state
        print(f"Column: {state}", flush=True)

    def up(self) -> None:
        self._send(UP, "UP")

    def down(self) -> None:
        self._send(DOWN, "DOWN")

    def stop(self) -> None:
        self._send(STOP, "STOPPED")


def list_serial_ports() -> list[str]:
    return [f"{port.device}\t{port.description}" for port in list_ports.comports()]


def resolve_port(requested: str | None) -> str:
    if requested:
        return requested
    ports = list(list_ports.comports())
    if not ports:
        raise SystemExit(
            "No serial port found. Plug in the board and pass --port, for example /dev/ttyUSB0."
        )
    if len(ports) > 1:
        lines = "\n".join(f"  {port.device}\t{port.description}" for port in ports)
        raise SystemExit(f"More than one serial port is connected:\n{lines}\nPass --port to choose one.")
    return ports[0].device


def run_hold(column: Column) -> None:
    """Hold an arrow to move. Release it to stop. The listener is global."""
    from pynput import keyboard

    held: set[str] = set()
    lock = threading.Lock()

    def apply() -> None:
        with lock:
            raising = "up" in held
            lowering = "down" in held
        if raising and not lowering:
            column.up()
        elif lowering and not raising:
            column.down()
        else:
            column.stop()

    def direction(key: keyboard.Key | keyboard.KeyCode) -> str | None:
        if key == keyboard.Key.up:
            return "up"
        if key == keyboard.Key.down:
            return "down"
        return None

    def on_press(key: keyboard.Key | keyboard.KeyCode) -> bool | None:
        if key == keyboard.Key.esc:
            return False
        name = direction(key)
        if name is None:
            return None
        with lock:
            if name in held:
                return None
            held.add(name)
        apply()
        return None

    def on_release(key: keyboard.Key | keyboard.KeyCode) -> None:
        name = direction(key)
        if name is None:
            return
        with lock:
            held.discard(name)
        apply()

    print("Hold Up to raise the column. Hold Down to lower it. Release to stop.")
    print("Esc or Ctrl+C quits. Arrow keys are read from any focused window.")
    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()


def run_latch(column: Column) -> None:
    """Terminal-only control. The motor keeps running until Space, the other arrow, or q."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    print("Up raises the column, Down lowers it, Space stops, q quits.")
    print("The motor keeps running until you stop it.")
    try:
        tty.setcbreak(fd)
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            key = sys.stdin.read(1)
            if key == "\x1b":
                if not _read_arrow(column):
                    break
                continue
            if key in (" ", "s", "S"):
                column.stop()
            elif key in ("q", "Q", "\x03"):
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _read_arrow(column: Column) -> bool:
    """Consume an escape sequence. Return False when a bare Esc should quit."""
    ready, _, _ = select.select([sys.stdin], [], [], 0.05)
    if not ready:
        return False
    second = sys.stdin.read(1)
    if second not in ("[", "O"):
        return True
    ready, _, _ = select.select([sys.stdin], [], [], 0.05)
    if not ready:
        return True
    arrow = sys.stdin.read(1)
    if arrow == "A":
        column.up()
    elif arrow == "B":
        column.down()
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jog the column motor with the arrow keys.")
    parser.add_argument("--port", help="Serial port, for example /dev/ttyUSB0 or /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument(
        "--reset-delay",
        type=float,
        default=2.0,
        help="Seconds to wait after opening the port so the board can finish resetting",
    )
    parser.add_argument(
        "--mode",
        choices=("hold", "latch"),
        default="hold",
        help="hold: move only while the arrow is held (default). latch: arrow starts motion, Space stops it",
    )
    parser.add_argument("--list-ports", action="store_true", help="Print serial ports and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_ports:
        ports = list_serial_ports()
        if not ports:
            print("No serial ports found.")
            return
        print("\n".join(ports))
        return

    port = resolve_port(args.port)
    print(f"Opening {port} at {args.baud} baud.")
    try:
        column = Column(port, args.baud, args.reset_delay)
    except serial.SerialException as exc:
        raise SystemExit(
            f"Could not open {port}: {exc}\n"
            "Check the port name and that your user is in the dialout group."
        ) from exc

    try:
        if args.mode == "hold":
            try:
                run_hold(column)
            except Exception as exc:
                raise SystemExit(
                    f"Could not read the arrow keys ({exc}).\n"
                    "Run again with --mode latch to control the column from this terminal."
                ) from exc
        else:
            run_latch(column)
    except KeyboardInterrupt:
        pass
    finally:
        column.close()


if __name__ == "__main__":
    main()
