# DroneOpenpilot User Manual

## Overview

DroneOpenpilot is an openpilot-inspired navigation HUD that uses a live
camera feed, monocular depth estimation (MiDaS), YOLOv5n person detection,
and obstacle avoidance to provide a drone-style heads-up display with
waypoint navigation.

It is designed to run on **Raspberry Pi 5 with Pi Camera Module 2**, but
also works on any laptop or desktop with a USB/built-in webcam.

---

## 1. Hardware Requirements

| Component          | Recommended                        | Minimum              |
|--------------------|------------------------------------|----------------------|
| Computer           | Raspberry Pi 5 (8 GB)              | Any x86_64 / aarch64 |
| Camera             | Pi Camera Module 2                 | USB webcam           |
| Storage            | 16 GB+ microSD (Pi) or SSD         | 8 GB free            |
| Display (optional) | HDMI monitor or VNC                | OpenCV window        |

---

## 2. Software Setup

### 2.1 System packages (Raspberry Pi OS Bookworm)

```bash
sudo apt update && sudo apt install -y \
    python3-pip python3-venv \
    libcamera-apps libcamera-dev \
    python3-libcamera python3-picamera2 \
    libopencv-dev
```

### 2.2 Python environment

```bash
cd /path/to/comms
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> On Raspberry Pi OS you may need `--break-system-packages` or use the
> system Python directly if picamera2 was installed via apt.

### 2.3 Enable Pi Camera

```bash
# Verify camera is detected
libcamera-hello --timeout 2000

# If not detected, enable in raspi-config:
sudo raspi-config
# -> Interface Options -> Camera -> Enable
# Reboot
```

### 2.4 Verify camera device

```bash
ls /dev/video*
# You should see /dev/video0 (or similar)
```

---

## 3. Configuration

All settings live in `config/system_config.yaml`.

### 3.1 Camera backend

```yaml
camera:
  backend: "auto"       # "auto" | "picamera2" | "opencv"
  width: 640
  height: 480
  fps: 30
```

- **auto** (default): tries Pi Camera 2 first, falls back to OpenCV.
- **picamera2**: forces Pi Camera 2 (fails if library not installed).
- **opencv**: forces OpenCV VideoCapture (USB webcam / laptop camera).

### 3.2 Person detection

```yaml
person:
  enabled: true
  model_type: "yolov5n"
  device: "cpu"
  conf_thresh: 0.40
  iou_thresh: 0.45
  max_detections: 10
  input_size: 384       # smaller = faster on Pi 5
```

Set `enabled: false` to disable person detection entirely (saves CPU).
Lower `input_size` (e.g. 320) for more FPS at the cost of detection range.

### 3.3 Pipeline mode

```yaml
pipeline:
  mode: "advanced"              # "basic" or "advanced"
  depth_every_n_frames: 2       # run MiDaS every N frames
  person_every_n_frames: 2      # run YOLO every N frames
  input_scale: 0.5              # downscale before models
```

| Setting              | Basic      | Advanced (recommended for Pi 5) |
|----------------------|------------|---------------------------------|
| mode                 | basic      | advanced                        |
| depth_every_n_frames | 1          | 2-3                             |
| person_every_n_frames| 1          | 2-3                             |
| input_scale          | 1.0        | 0.5                             |

In **advanced** mode, heavy neural-network inference (MiDaS and YOLO) is
run every N frames instead of every frame.  Between inference frames the
last results are reused, giving a significant FPS boost on constrained
hardware like the Pi 5 while keeping the HUD responsive.

### 3.4 Depth estimation

```yaml
depth:
  model_type: "MiDaS_small"    # MiDaS_small | DPT_Hybrid | DPT_Large
  device: "cpu"
```

`MiDaS_small` is strongly recommended for Pi 5.  The larger models are
too slow for real-time use without a GPU.

---

## 4. Running

```bash
python main.py
```

An OpenCV window opens showing the live camera feed with the HUD overlay.

---

## 5. Controls

| Input                 | Action                                          |
|-----------------------|-------------------------------------------------|
| **Left-click on person** | Select as target (box green -> red, waypoint arrow points to them) |
| **Left-click on person again** | Deselect target (box red -> green) |
| **Left-click elsewhere** | Set a navigation waypoint at that screen location |
| **c**                 | Clear all waypoints and deselect target          |
| **r**                 | Reset simulated drone to origin                  |
| **d**                 | Toggle depth-map overlay (top-right inset)       |
| **q** / **ESC**       | Quit                                             |

---

## 6. HUD Elements

### 6.1 Centre reticle

A small crosshair at screen centre.  Always visible for orientation.

### 6.2 Path line

An openpilot-style yellow lane drawn from the bottom-centre of the screen
curving toward the active waypoint direction.

### 6.3 Waypoint arrow

A large yellow chevron above the path line.  Points in the bearing of
the active waypoint or, if a person is targeted, toward that person.
Below the arrow: distance (metres) and label.

When no user waypoint is set, a "CLICK TO SET WAYPOINT" prompt appears.

### 6.4 Person boxes

- **Green box** — detected person, not targeted.  Labelled
  `Person N (X.Xm)` with estimated depth.
- **Red box with corner brackets** — selected target person.  Labelled
  `TARGET PN (X.Xm)`.

### 6.5 Obstacle overlay

Semi-transparent red (danger) and orange (warning) zones computed from
the depth map.  Individual obstacle bounding boxes with distance labels.

### 6.6 Compass bar

Top-centre compass showing cardinal directions and current heading.

### 6.7 Info panel (bottom-right)

When a person is targeted: shows target name, distance, bearing,
confidence.  Otherwise: active waypoint name, distance, bearing,
altitude difference.

### 6.8 Action banner

Bottom-centre banner appears for non-NAVIGATE states:
AVOID_LEFT, AVOID_RIGHT, STOP, HOVER, WAYPOINT_REACHED.

### 6.9 Readouts

- **Centre**: current speed (m/s)
- **Top-left**: altitude and max speed badges
- **Bottom-left**: FPS counter
- **Bottom-right**: battery percentage

---

## 7. Person Detection and Navigation Behaviour

### Detection

YOLOv5n runs on every N-th frame (configurable), detects people, and
assigns stable IDs using centroid tracking.  IDs persist across frames
as long as the person stays within tracking range.

### Avoidance (default)

People appear close in the depth map and are therefore treated as
obstacles by the path planner.  The system avoids them automatically:
it will steer left or right and slow down, exactly as it would for any
other obstacle.

### Targeting

Click on a person's bounding box to select them as a visual target.
The waypoint arrow and info panel switch to show that person's bearing
and depth.  The underlying navigation still avoids all obstacles
(including the targeted person) — targeting is a visual-focus feature,
not a "fly into them" command.

Click the targeted person again, press **c**, or click empty space to
deselect.

---

## 8. Performance Tips for Raspberry Pi 5

1. **Use 640x480 resolution** (default).  Higher resolutions increase
   model inference time quadratically.

2. **Use advanced pipeline mode** with `depth_every_n_frames: 3` and
   `person_every_n_frames: 2` for best FPS.

3. **Set `input_scale: 0.5`** so models process a 320x240 image instead
   of 640x480.

4. **Lower YOLO `input_size` to 320** if detections are not needed at
   long range.

5. **Disable person detection** (`person.enabled: false`) if not needed —
   this removes one heavy model pass per cycle.

6. **Use MiDaS_small** (not DPT_Hybrid or DPT_Large).

7. **Ensure good ventilation** — sustained inference will heat the Pi 5.
   A heatsink or active cooler is recommended.

Expected FPS ranges on Raspberry Pi 5 (8 GB) at 640x480:

| Configuration                           | Approx. FPS |
|-----------------------------------------|-------------|
| Basic, no person detection              | 3-5         |
| Basic, with person detection            | 2-3         |
| Advanced (scale=0.5, skip=2), no person | 8-12        |
| Advanced (scale=0.5, skip=2), with person | 5-8       |

---

## 9. Troubleshooting

| Issue                              | Solution                                          |
|------------------------------------|---------------------------------------------------|
| Camera not found                   | Check `device_index` in config; run `ls /dev/video*` |
| picamera2 import error             | `sudo apt install python3-picamera2` or use `backend: "opencv"` |
| YOLO model download fails          | Ensure internet access; model is cached after first download |
| Very low FPS                       | Switch to advanced pipeline mode, lower resolution, lower input_scale |
| Depth map looks flat               | Ensure MiDaS model downloaded correctly; try restarting |
| Person boxes flickering            | Lower `conf_thresh` slightly or increase `person_every_n_frames` |
