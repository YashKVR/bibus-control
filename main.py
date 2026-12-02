"""Jog the column motor from a pygame window.

The Arduino sketch listens at 115200 baud for one character:
  U  drive the column upward
  D  drive the column downward
  S  stop

Hold Up to raise the column and Down to lower it. Releasing the key sends S.
Arrow keys are handled by the window, so the terminal does not echo them.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
import serial
from serial.tools import list_ports

UP = b"U"
DOWN = b"D"
STOP = b"S"

WINDOW = (480, 240)
STOPPED_COLOR = (48, 50, 54)
UP_COLOR = (32, 122, 72)
DOWN_COLOR = (36, 86, 158)


class Column:
    def __init__(self, port: str, baud: int, reset_delay: float) -> None:
        self._ser = serial.Serial(port, baud, timeout=0.1)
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


def apply_keys(column: Column, held: set[int]) -> tuple[str, tuple[int, int, int]]:
    raising = pygame.K_UP in held
    lowering = pygame.K_DOWN in held
    if raising and not lowering:
        column.up()
        return "UP", UP_COLOR
    if lowering and not raising:
        column.down()
        return "DOWN", DOWN_COLOR
    column.stop()
    return "STOPPED", STOPPED_COLOR


def draw(screen: pygame.Surface, label: str, color: tuple[int, int, int], font: pygame.font.Font, hint_font: pygame.font.Font) -> None:
    screen.fill(color)
    title = font.render(label, True, (255, 255, 255))
    hint = hint_font.render("Hold Up or Down. Release to stop. Esc quits.", True, (230, 230, 230))
    screen.blit(title, title.get_rect(center=(WINDOW[0] // 2, 100)))
    screen.blit(hint, hint.get_rect(center=(WINDOW[0] // 2, 175)))
    pygame.display.flip()


def run(column: Column) -> None:
    """Hold an arrow in the control window to move. Release it to stop."""
    try:
        pygame.display.init()
        pygame.font.init()
    except pygame.error as exc:
        raise SystemExit(f"Could not open the control window: {exc}") from exc

    pygame.key.set_repeat(0)
    screen = pygame.display.set_mode(WINDOW)
    pygame.display.set_caption("Column control")
    font = pygame.font.Font(None, 84)
    hint_font = pygame.font.Font(None, 28)
    clock = pygame.time.Clock()
    held: set[int] = set()

    print("Use the Column control window. Hold Up or Down, release to stop.")
    try:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_UP, pygame.K_DOWN):
                        held.add(event.key)
                elif event.type == pygame.KEYUP:
                    held.discard(event.key)
                elif event.type in (pygame.WINDOWFOCUSLOST, pygame.WINDOWMINIMIZED):
                    held.clear()

            label, color = apply_keys(column, held)
            draw(screen, label, color, font, hint_font)
            clock.tick(60)
    finally:
        pygame.quit()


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
        run(column)
    except KeyboardInterrupt:
        pass
    finally:
        column.close()


if __name__ == "__main__":
    main()
