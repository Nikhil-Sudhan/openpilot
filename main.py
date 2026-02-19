"""
DroneOpenpilot — Advanced drone navigation system inspired by comma.ai openpilot.

Live mode: uses Pi Camera 2 (preferred) or laptop webcam for real-time depth
estimation, person detection, obstacle avoidance, waypoint HUD overlay, and
MAVLink command generation.

Controls (OpenCV window):
  Left-click on person : Select as target (box turns red, waypoint points to them)
  Left-click elsewhere : Set waypoint at clicked location
  'c'                  : Clear all waypoints and deselect target
  'r'                  : Reset drone position to origin
  'd'                  : Toggle depth map overlay
  'q' / ESC            : Quit
"""

import sys
import time
import yaml
import cv2
import numpy as np
from colorama import init as colorama_init, Fore, Style

from vision.camera_handler import CameraHandler
from vision.depth_estimator import DepthEstimator
from vision.obstacle_detector import ObstacleDetector
from vision.person_detector import PersonDetector
from navigation.waypoint_manager import WaypointManager
from navigation.path_planner import PathPlanner
from navigation.mavlink_generator import MAVLinkGenerator
from display.hud_renderer import HUDRenderer
from display.terminal_display import TerminalDisplay
from utils.safety_monitor import SafetyMonitor


def load_config(path="config/system_config.yaml"):
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[WARN] Config file not found at {path}, using defaults.")
        return {}


def print_banner():
    banner = (
        f"\n{Fore.GREEN}"
        f"+==============================================================+\n"
        f"|               DRONE OPENPILOT  v0.2.0                        |\n"
        f"|       Advanced Drone Navigation — Inspired by comma.ai       |\n"
        f"+==============================================================+\n"
        f"|  Click on person to target  |  Click elsewhere to set WP     |\n"
        f"|  'c' = clear   'r' = reset  'd' = depth   'q' = quit        |\n"
        f"+==============================================================+\n"
        f"{Style.RESET_ALL}"
    )
    print(banner)


def _click_hits_person(cx, cy, persons):
    """Return the PersonDetection whose box contains (cx, cy), or None."""
    if not persons:
        return None
    for p in persons:
        x1 = p.x - p.w // 2
        y1 = p.y - p.h // 2
        x2 = p.x + p.w // 2
        y2 = p.y + p.h // 2
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return p
    return None


def main():
    colorama_init()
    print_banner()

    cfg = load_config()
    cam_cfg = cfg.get("camera", {})
    depth_cfg = cfg.get("depth", {})
    obs_cfg = cfg.get("obstacle", {})
    nav_cfg = cfg.get("navigation", {})
    mav_cfg = cfg.get("mavlink", {})
    person_cfg = cfg.get("person", {})
    pipe_cfg = cfg.get("pipeline", {})

    # --- Pipeline settings ---
    pipe_mode = pipe_cfg.get("mode", "basic")
    depth_every_n = pipe_cfg.get("depth_every_n_frames", 1)
    person_every_n = pipe_cfg.get("person_every_n_frames", 1)
    input_scale = pipe_cfg.get("input_scale", 1.0)

    if pipe_mode == "basic":
        depth_every_n = 1
        person_every_n = 1
        input_scale = 1.0

    # --- Initialise components ---
    camera = CameraHandler(
        device_index=cam_cfg.get("device_index", 0),
        width=cam_cfg.get("width", 640),
        height=cam_cfg.get("height", 480),
        target_fps=cam_cfg.get("fps", 30),
        backend=cam_cfg.get("backend", "auto"),
    )

    depth_estimator = DepthEstimator(
        model_type=depth_cfg.get("model_type", "MiDaS_small"),
        device=depth_cfg.get("device", "cpu"),
    )

    obstacle_detector = ObstacleDetector(
        danger_threshold=obs_cfg.get("danger_threshold", 0.75),
        warning_threshold=obs_cfg.get("warning_threshold", 0.45),
        min_obstacle_area=obs_cfg.get("min_obstacle_area", 1500),
    )

    person_enabled = person_cfg.get("enabled", True)
    person_detector = None
    if person_enabled:
        person_detector = PersonDetector(
            model_type=person_cfg.get("model_type", "yolov5n"),
            device=person_cfg.get("device", "cpu"),
            conf_thresh=person_cfg.get("conf_thresh", 0.40),
            iou_thresh=person_cfg.get("iou_thresh", 0.45),
            max_detections=person_cfg.get("max_detections", 10),
            input_size=person_cfg.get("input_size", 384),
        )

    waypoint_mgr = WaypointManager(
        default_altitude=nav_cfg.get("default_altitude", 5.0),
    )

    path_planner = PathPlanner(
        max_speed=nav_cfg.get("max_speed", 5.0),
        avoidance_margin=nav_cfg.get("avoidance_margin", 2.0),
        waypoint_reach_radius=nav_cfg.get("waypoint_reach_radius", 1.0),
    )

    mavlink_gen = MAVLinkGenerator(
        system_id=mav_cfg.get("system_id", 1),
        component_id=mav_cfg.get("component_id", 1),
    )

    hud = HUDRenderer()
    display = TerminalDisplay()
    safety = SafetyMonitor(
        max_altitude=nav_cfg.get("max_altitude", 120.0),
        min_altitude=nav_cfg.get("min_altitude", 0.5),
        max_speed=nav_cfg.get("max_speed", 5.0),
        geofence_radius=nav_cfg.get("geofence_radius", 2000.0),
    )

    show_depth = False
    selected_person_id = None
    persons = []

    # --- Open camera ---
    try:
        camera.open()
    except RuntimeError as e:
        print(f"{Fore.RED}[ERROR] {e}{Style.RESET_ALL}")
        sys.exit(1)

    # --- Load models ---
    depth_estimator.load_model()
    if person_detector is not None:
        person_detector.load_model()

    display.create_window()

    print(f"\n{Fore.GREEN}[READY] System initialised. "
          f"Pipeline={pipe_mode}  depth_every={depth_every_n}  "
          f"person_every={person_every_n}  scale={input_scale}"
          f"{Style.RESET_ALL}\n")

    last_time = time.time()
    frame_count = 0
    depth_map = None
    obstacle_map = None
    nav_cmd = None

    try:
        while True:
            now = time.time()
            dt = now - last_time
            last_time = now

            # --- 1. Capture frame ---
            frame, _ = camera.read()
            if frame is None:
                time.sleep(0.01)
                continue

            h_frame, w_frame = frame.shape[:2]

            # --- 2. Prepare scaled frame for heavy models ---
            if input_scale < 1.0:
                sw = max(64, int(w_frame * input_scale))
                sh = max(64, int(h_frame * input_scale))
                frame_small = cv2.resize(frame, (sw, sh),
                                         interpolation=cv2.INTER_LINEAR)
            else:
                frame_small = frame

            # --- 3. Depth estimation (skip-frame in advanced mode) ---
            run_depth = (frame_count % depth_every_n == 0)
            if run_depth:
                depth_small = depth_estimator.estimate(frame_small)
                if input_scale < 1.0:
                    depth_map = cv2.resize(
                        depth_small, (w_frame, h_frame),
                        interpolation=cv2.INTER_LINEAR,
                    )
                else:
                    depth_map = depth_small

            # --- 4. Obstacle detection (always runs on cached depth) ---
            if depth_map is not None:
                obstacle_map = obstacle_detector.detect(depth_map)

            # --- 5. Person detection (skip-frame in advanced mode) ---
            run_person = (person_detector is not None
                          and frame_count % person_every_n == 0)
            if run_person:
                persons = person_detector.detect(frame, depth_map)

            # --- 6. Handle mouse clicks ---
            click = display.get_click()
            if click is not None:
                cx, cy = click
                hit = _click_hits_person(cx, cy, persons)
                if hit is not None:
                    if selected_person_id == hit.id:
                        selected_person_id = None
                        print(f"\n{Fore.YELLOW}[TARGET] Deselected "
                              f"Person {hit.id}{Style.RESET_ALL}")
                    else:
                        selected_person_id = hit.id
                        print(f"\n{Fore.RED}[TARGET] Locked onto "
                              f"Person {hit.id}{Style.RESET_ALL}")
                else:
                    selected_person_id = None
                    wp = waypoint_mgr.add_waypoint_from_click(
                        cx, cy, w_frame, h_frame
                    )
                    print(f"\n{Fore.CYAN}[WAYPOINT] Set {wp.label} at "
                          f"({wp.x:.1f}, {wp.y:.1f}, {wp.z:.1f})"
                          f"{Style.RESET_ALL}")

            # --- 7. Path planning ---
            nav_cmd = path_planner.plan(waypoint_mgr, obstacle_map, dt)

            # --- 8. Safety checks ---
            violations = safety.check(waypoint_mgr, nav_cmd)
            for v in violations:
                print(f"\n{v}")

            # --- 9. Simulate drone movement ---
            path_planner.simulate_step(waypoint_mgr, nav_cmd, dt)

            # --- 10. Generate MAVLink commands ---
            mav_messages = mavlink_gen.generate_all(nav_cmd, obstacle_map)

            # --- 11. Render HUD ---
            hud_frame = hud.render(
                frame, obstacle_map, nav_cmd, waypoint_mgr,
                fps=camera.get_fps(),
                persons=persons,
                selected_person_id=selected_person_id,
            )

            if show_depth and depth_map is not None:
                depth_vis = cv2.applyColorMap(
                    (depth_map * 255).astype(np.uint8), cv2.COLORMAP_MAGMA
                )
                depth_vis = cv2.resize(
                    depth_vis, (w_frame // 4, h_frame // 4)
                )
                dh, dw = depth_vis.shape[:2]
                hud_frame[10:10 + dh,
                          w_frame - dw - 10:w_frame - 10] = depth_vis

            bat = safety.get_battery()
            bat_color = ((0, 255, 0) if bat > 50
                         else (0, 165, 255) if bat > 20
                         else (0, 0, 255))
            cv2.putText(
                hud_frame, f"BAT {bat:.0f}%",
                (hud_frame.shape[1] - 130, hud_frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, bat_color, 2, cv2.LINE_AA,
            )

            # --- 12. Display ---
            display.show_frame(hud_frame)

            frame_count += 1
            if frame_count % 15 == 0:
                display.print_mavlink(mav_messages)
                display.print_status(waypoint_mgr, nav_cmd, obstacle_map)

            # --- 13. Key handling ---
            key = display.check_key()
            if key == ord('q') or key == 27:
                break
            elif key == ord('c'):
                waypoint_mgr.clear_waypoints()
                selected_person_id = None
                if person_detector is not None:
                    person_detector.reset_tracker()
                print(f"\n{Fore.YELLOW}[INFO] Waypoints cleared, "
                      f"target deselected.{Style.RESET_ALL}")
            elif key == ord('r'):
                waypoint_mgr.update_drone_state(0, 0, 5.0, 0, 0)
                waypoint_mgr.clear_waypoints()
                safety.battery_pct = 100.0
                selected_person_id = None
                if person_detector is not None:
                    person_detector.reset_tracker()
                print(f"\n{Fore.YELLOW}[INFO] Drone reset to origin."
                      f"{Style.RESET_ALL}")
            elif key == ord('d'):
                show_depth = not show_depth
                print(f"\n{Fore.YELLOW}[INFO] Depth overlay: "
                      f"{'ON' if show_depth else 'OFF'}{Style.RESET_ALL}")

    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}[INFO] Interrupted by user.{Style.RESET_ALL}")
    finally:
        print(f"\n{Fore.GREEN}[SHUTDOWN] Releasing resources..."
              f"{Style.RESET_ALL}")
        camera.release()
        display.destroy()
        print(f"{Fore.GREEN}[SHUTDOWN] Done.{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
