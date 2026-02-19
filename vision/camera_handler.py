"""
Camera capture abstraction with automatic Pi Camera 2 / OpenCV fallback.

Selection priority (when backend="auto"):
  1. picamera2 — native Raspberry Pi Camera Module 2 driver
  2. OpenCV VideoCapture — USB webcam / laptop camera / any V4L2 device
"""

import platform
import time

import cv2
import numpy as np


def _is_raspberry_pi() -> bool:
    """Best-effort detection of Raspberry Pi hardware."""
    machine = platform.machine().lower()
    if "aarch64" in machine or "armv" in machine:
        try:
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo = f.read().lower()
            if "raspberry" in cpuinfo or "bcm" in cpuinfo:
                return True
        except FileNotFoundError:
            pass
    return False


def _picamera2_available() -> bool:
    try:
        import picamera2  # noqa: F401
        return True
    except ImportError:
        return False


class CameraHandler:
    """Captures frames from Pi Camera 2 or a regular USB/laptop webcam."""

    def __init__(
        self,
        device_index=0,
        width=1280,
        height=720,
        target_fps=30,
        backend="auto",
    ):
        self.device_index = device_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.backend = backend
        self.frame_interval = 1.0 / target_fps

        self._use_picamera = False
        self._picam = None
        self.cap = None

        self.last_frame_time = 0.0
        self.actual_fps = 0.0
        self._fps_samples: list[float] = []

    def open(self):
        """Open the camera, preferring Pi Camera when available."""
        want_pi = self.backend in ("auto", "picamera2")

        if want_pi and _picamera2_available():
            self._open_picamera()
            return

        if self.backend == "picamera2":
            raise RuntimeError(
                "picamera2 backend requested but library is not installed."
            )

        self._open_opencv()

    # ---- Pi Camera 2 --------------------------------------------------

    def _open_picamera(self):
        from picamera2 import Picamera2

        self._picam = Picamera2()

        config = self._picam.create_preview_configuration(
            main={"size": (self.width, self.height), "format": "BGR888"},
        )
        self._picam.configure(config)
        self._picam.start()
        time.sleep(0.5)

        self._use_picamera = True
        actual_w, actual_h = self.width, self.height
        self.width = actual_w
        self.height = actual_h
        print(f"[Camera] Opened Pi Camera 2: {actual_w}x{actual_h}")

    # ---- OpenCV --------------------------------------------------------

    def _open_opencv(self):
        self.cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.device_index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self.device_index}"
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = actual_w
        self.height = actual_h
        self._use_picamera = False
        print(f"[Camera] Opened OpenCV device {self.device_index}: "
              f"{actual_w}x{actual_h}")

    # ---- Frame reading -------------------------------------------------

    def read(self):
        """Read a single frame. Returns (frame, dt)."""
        now = time.time()
        dt = now - self.last_frame_time if self.last_frame_time > 0 else 0.0

        frame = self._grab_frame()
        if frame is None:
            return None, dt

        self.last_frame_time = time.time()

        if dt > 0:
            self._fps_samples.append(1.0 / dt)
            if len(self._fps_samples) > 30:
                self._fps_samples.pop(0)
            self.actual_fps = float(np.mean(self._fps_samples))

        return frame, dt

    def _grab_frame(self):
        if self._use_picamera and self._picam is not None:
            frame = self._picam.capture_array()
            if frame is None:
                return None
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            return frame

        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return frame
        return None

    # ---- Accessors -----------------------------------------------------

    def get_fps(self) -> float:
        return self.actual_fps

    def release(self):
        if self._picam is not None:
            try:
                self._picam.stop()
                self._picam.close()
            except Exception:
                pass
            self._picam = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self):
        self.release()
