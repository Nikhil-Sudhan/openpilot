import cv2
import math
import time
import numpy as np

from vision.obstacle_detector import ObstacleMap
from navigation.path_planner import NavigationCommand


class HUDRenderer:
    """
    Renders an openpilot-inspired HUD overlay on the camera feed.

    Key elements:
      - Green border (like comma 3X device frame)
      - Speed readout
      - Waypoint direction arrow (obstacle-aware, smoothed, hides on STOP)
      - Centre reticle (always visible for orientation)
      - Path trajectory line
      - Obstacle colour-coded overlays (green / yellow / red)
      - Person detection boxes (green = detected, red = targeted)
      - Compass bar
    """

    BORDER_COLOR = (0, 200, 0)
    PATH_COLOR = (0, 255, 255)
    WAYPOINT_COLOR = (0, 255, 255)
    DANGER_COLOR = (0, 0, 255)
    WARNING_COLOR = (0, 165, 255)
    SAFE_COLOR = (0, 255, 0)
    TEXT_COLOR = (255, 255, 255)
    TEXT_BG = (0, 0, 0)
    HORIZON_COLOR = (0, 200, 200)
    COMPASS_COLOR = (255, 255, 255)
    PERSON_COLOR = (0, 255, 0)
    TARGET_COLOR = (0, 0, 255)
    RETICLE_COLOR = (0, 255, 255)

    # Arrow smoothing — higher = faster response, lower = smoother
    _ARROW_SMOOTH = 0.18

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_small = cv2.FONT_HERSHEY_PLAIN

        # Smoothed arrow bearing (degrees) — updated every frame
        self._smooth_bearing: float = 0.0
        self._arrow_initialised: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(
        self,
        frame,
        obstacle_map: ObstacleMap,
        nav_cmd: NavigationCommand,
        waypoint_mgr,
        fps: float = 0.0,
        persons=None,
        selected_person_id=None,
    ):
        """Draw the full HUD on a copy of frame and return it."""
        overlay = frame.copy()
        h, w = overlay.shape[:2]

        self._draw_obstacle_overlay(overlay, obstacle_map, w, h)
        # Arrow runs first so it updates _smooth_bearing; path line reads it.
        self._draw_waypoint_arrow(overlay, nav_cmd, waypoint_mgr, w, h,
                                  persons, selected_person_id)
        self._draw_path_line(overlay, nav_cmd, w, h)
        self._draw_reticle(overlay, w, h)
        self._draw_person_overlay(overlay, persons, selected_person_id, w, h)
        self._draw_compass(overlay, waypoint_mgr, w, h)
        self._draw_speed_altitude(overlay, nav_cmd, waypoint_mgr, w, h)
        self._draw_waypoint_info(overlay, nav_cmd, waypoint_mgr, w, h,
                                 persons, selected_person_id)
        self._draw_action_banner(overlay, nav_cmd, w, h)
        self._draw_border(overlay, w, h)
        self._draw_fps(overlay, fps)

        return overlay

    # ------------------------------------------------------------------
    # Centre reticle — always visible for orientation
    # ------------------------------------------------------------------

    def _draw_reticle(self, img, w, h):
        cx, cy = w // 2, h // 2
        size = 18
        gap = 6
        color = self.RETICLE_COLOR
        cv2.line(img, (cx - size, cy), (cx - gap, cy), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx + gap, cy), (cx + size, cy), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - size), (cx, cy - gap), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy + gap), (cx, cy + size), color, 1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 3, color, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Border (comma-style green frame)
    # ------------------------------------------------------------------

    def _draw_border(self, img, w, h):
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), self.BORDER_COLOR, 3)

    # ------------------------------------------------------------------
    # Obstacle overlay
    # ------------------------------------------------------------------

    def _draw_obstacle_overlay(self, img, obs_map: ObstacleMap, w, h):
        if obs_map is None:
            return

        overlay = img.copy()
        if obs_map.danger_mask is not None:
            danger_rgb = np.zeros_like(img)
            danger_rgb[:, :] = self.DANGER_COLOR
            mask = obs_map.danger_mask > 0
            overlay[mask] = cv2.addWeighted(
                img, 0.5, danger_rgb, 0.5, 0
            )[mask]

        if obs_map.warning_mask is not None:
            warn_rgb = np.zeros_like(img)
            warn_rgb[:, :] = self.WARNING_COLOR
            mask = obs_map.warning_mask > 0
            overlay[mask] = cv2.addWeighted(
                img, 0.7, warn_rgb, 0.3, 0
            )[mask]

        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

        for obs in obs_map.obstacles:
            color = self.DANGER_COLOR if obs.zone == "danger" else self.WARNING_COLOR
            x1 = obs.x - obs.w // 2
            y1 = obs.y - obs.h // 2
            x2 = obs.x + obs.w // 2
            y2 = obs.y + obs.h // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{obs.zone[0].upper()} {obs.distance:.2f}"
            self._draw_text_bg(img, label, (x1, y1 - 5), 0.5, color)

    # ------------------------------------------------------------------
    # Person overlay — green boxes for detected, red for targeted
    # ------------------------------------------------------------------

    def _draw_person_overlay(self, img, persons, selected_person_id, w, h):
        if not persons:
            return

        for p in persons:
            is_target = (selected_person_id is not None
                         and p.id == selected_person_id)
            color = self.TARGET_COLOR if is_target else self.PERSON_COLOR
            thickness = 3 if is_target else 2

            x1 = p.x - p.w // 2
            y1 = p.y - p.h // 2
            x2 = p.x + p.w // 2
            y2 = p.y + p.h // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            depth_m = p.depth * 10.0 if p.depth > 0 else 0.0
            label = f"Person {p.id} ({depth_m:.1f}m)"
            if is_target:
                label = f"TARGET P{p.id} ({depth_m:.1f}m)"

            label_y = max(y1 - 8, 15)
            self._draw_text_bg(img, label, (x1, label_y), 0.55, color)

            if is_target:
                corner_len = min(p.w, p.h) // 4
                cl = corner_len
                cv2.line(img, (x1, y1), (x1 + cl, y1), self.TARGET_COLOR, 3)
                cv2.line(img, (x1, y1), (x1, y1 + cl), self.TARGET_COLOR, 3)
                cv2.line(img, (x2, y1), (x2 - cl, y1), self.TARGET_COLOR, 3)
                cv2.line(img, (x2, y1), (x2, y1 + cl), self.TARGET_COLOR, 3)
                cv2.line(img, (x1, y2), (x1 + cl, y2), self.TARGET_COLOR, 3)
                cv2.line(img, (x1, y2), (x1, y2 - cl), self.TARGET_COLOR, 3)
                cv2.line(img, (x2, y2), (x2 - cl, y2), self.TARGET_COLOR, 3)
                cv2.line(img, (x2, y2), (x2, y2 - cl), self.TARGET_COLOR, 3)

    # ------------------------------------------------------------------
    # Path trajectory (openpilot-style lane line from bottom-centre)
    # Uses the same smoothed obstacle-aware bearing as the arrow.
    # ------------------------------------------------------------------

    def _draw_path_line(self, img, nav_cmd: NavigationCommand, w, h):
        if nav_cmd is None:
            return

        # Use the smoothed bearing so path and arrow always agree
        bearing_rad = math.radians(self._smooth_bearing)

        cx = w // 2
        bot_y = h - 10
        top_y = int(h * 0.30)

        lateral = int(math.sin(bearing_rad) * w * 0.35)

        pts_left = []
        pts_right = []
        lane_half = 35

        steps = 25
        for i in range(steps + 1):
            t = i / steps
            y = int(bot_y + (top_y - bot_y) * t)
            x_offset = int(lateral * t * t)
            spread = int(lane_half * (1.0 - t * 0.65))
            pts_left.append((cx + x_offset - spread, y))
            pts_right.append((cx + x_offset + spread, y))

        pts_right.reverse()
        polygon = np.array(pts_left + pts_right, dtype=np.int32)
        path_overlay = img.copy()
        cv2.fillPoly(path_overlay, [polygon], self.PATH_COLOR)
        cv2.addWeighted(path_overlay, 0.20, img, 0.80, 0, img)

        centre_pts = []
        for i in range(steps + 1):
            t = i / steps
            y = int(bot_y + (top_y - bot_y) * t)
            x_offset = int(lateral * t * t)
            centre_pts.append((cx + x_offset, y))
        for i in range(len(centre_pts) - 1):
            cv2.line(img, centre_pts[i], centre_pts[i + 1],
                     self.PATH_COLOR, 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Waypoint direction arrow
    # Rules:
    #   1. Bearing reflects actual avoidance (derived from cmd vx/vy).
    #   2. Arrow hidden when closest obstacle < 3 m (STOP state).
    #   3. Bearing is exponentially smoothed — no jitter.
    #   4. Glow pulses with avoidance intensity — dynamic feel.
    # ------------------------------------------------------------------

    def _draw_waypoint_arrow(self, img, nav_cmd, wp_mgr, w, h,
                             persons=None, selected_person_id=None):
        target_person = None
        if persons and selected_person_id is not None:
            for p in persons:
                if p.id == selected_person_id:
                    target_person = p
                    break

        # --- Determine raw bearing and color ---
        if target_person is not None:
            raw_bearing = ((target_person.x - w / 2) / (w / 2)) * 45.0
            label = f"TARGET P{target_person.id}"
            color = self.TARGET_COLOR
            is_stop = False
        elif nav_cmd is not None:
            # Rule 2: hide arrow on STOP (obstacle < 3 m equivalent)
            is_stop = (nav_cmd.action == "STOP")

            # Rule 1: derive bearing from actual velocity vector so it
            # reflects avoidance deflection, not just raw waypoint heading.
            if abs(nav_cmd.vx) > 0.001 or abs(nav_cmd.vy) > 0.001:
                raw_bearing = math.degrees(math.atan2(nav_cmd.vy, nav_cmd.vx))
                # atan2(vy, vx) gives bearing from +X axis; convert to our
                # frame where 0° = forward (+Y), positive = right.
                raw_bearing = raw_bearing  # already lateral-biased
            else:
                raw_bearing = nav_cmd.target_heading

            wp = wp_mgr.get_active_waypoint()
            label = wp.label if wp.label else f"WP-{wp.id}"
            color = self.WAYPOINT_COLOR
        else:
            self._draw_prompt(img, w, h)
            return

        # Rule 2: if STOP, still update smooth bearing but don't draw
        if is_stop:
            self._smooth_bearing = raw_bearing
            self._arrow_initialised = True
            return

        # Rule 3: exponential smoothing on bearing (shortest-path)
        if not self._arrow_initialised:
            self._smooth_bearing = raw_bearing
            self._arrow_initialised = True
        else:
            diff = (raw_bearing - self._smooth_bearing + 180) % 360 - 180
            self._smooth_bearing += diff * self._ARROW_SMOOTH

        bearing_rad = math.radians(self._smooth_bearing)

        # --- Geometry ---
        arrow_cx = w // 2 + int(math.sin(bearing_rad) * w * 0.14)
        arrow_cy = int(h * 0.27)

        arrow_len = 52
        tip_x = arrow_cx + int(math.sin(bearing_rad) * arrow_len)
        tip_y = arrow_cy - int(math.cos(bearing_rad) * arrow_len)
        perp_x = math.cos(bearing_rad)
        perp_y = math.sin(bearing_rad)
        base_x = arrow_cx - int(math.sin(bearing_rad) * 10)
        base_y = arrow_cy + int(math.cos(bearing_rad) * 10)
        wing = 22
        left_x  = base_x - int(perp_x * wing)
        left_y  = base_y - int(perp_y * wing)
        right_x = base_x + int(perp_x * wing)
        right_y = base_y + int(perp_y * wing)

        triangle = np.array(
            [[tip_x, tip_y], [left_x, left_y], [right_x, right_y]],
            dtype=np.int32,
        )

        # Rule 4: glow intensity pulses — stronger when avoiding
        avoidance_mag = 0.0
        if nav_cmd is not None:
            avoidance_mag = min(1.0, abs(nav_cmd.vy) / 3.0)
        pulse = 0.25 + 0.20 * math.sin(time.time() * 6.0)  # 6 rad/s oscillation
        glow_alpha = 0.20 + avoidance_mag * 0.30 + pulse * (0.10 + avoidance_mag * 0.10)
        glow_alpha = min(glow_alpha, 0.65)

        glow_wing = wing + 6
        glow_tri = np.array(
            [[tip_x, tip_y],
             [base_x - int(perp_x * glow_wing), base_y - int(perp_y * glow_wing)],
             [base_x + int(perp_x * glow_wing), base_y + int(perp_y * glow_wing)]],
            dtype=np.int32,
        )
        glow_overlay = img.copy()
        cv2.fillPoly(glow_overlay, [glow_tri], color)
        cv2.addWeighted(glow_overlay, glow_alpha, img, 1.0 - glow_alpha, 0, img)

        # Main arrow
        cv2.fillPoly(img, [triangle], color)
        cv2.polylines(img, [triangle], True, (255, 255, 255), 2, cv2.LINE_AA)

        # Label below arrow
        lw, _ = cv2.getTextSize(label, self.font, 0.55, 1)[0]
        self._draw_text_bg(
            img, label,
            (arrow_cx - lw // 2, arrow_cy + 58), 0.55, self.TEXT_COLOR
        )

    def _draw_prompt(self, img, w, h):
        """Show a subtle prompt when no active waypoint or target."""
        prompt = "CLICK TO SET WAYPOINT"
        (tw, th), _ = cv2.getTextSize(prompt, self.font, 0.6, 1)
        px = w // 2 - tw // 2
        py = int(h * 0.28)
        cv2.rectangle(img, (px - 8, py - th - 8), (px + tw + 8, py + 8),
                      (0, 0, 0), -1)
        cv2.rectangle(img, (px - 8, py - th - 8), (px + tw + 8, py + 8),
                      self.WAYPOINT_COLOR, 1)
        cv2.putText(img, prompt, (px, py), self.font, 0.6,
                    self.WAYPOINT_COLOR, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Compass bar at top
    # ------------------------------------------------------------------

    def _draw_compass(self, img, wp_mgr, w, h):
        heading = wp_mgr.drone_heading
        bar_y = 25
        bar_w = int(w * 0.5)
        bar_x = (w - bar_w) // 2

        cv2.rectangle(
            img, (bar_x, bar_y - 15), (bar_x + bar_w, bar_y + 15),
            (0, 0, 0), -1
        )
        cv2.rectangle(
            img, (bar_x, bar_y - 15), (bar_x + bar_w, bar_y + 15),
            self.COMPASS_COLOR, 1
        )

        directions = [
            (0, "N"), (45, "NE"), (90, "E"), (135, "SE"),
            (180, "S"), (225, "SW"), (270, "W"), (315, "NW"),
        ]

        for deg, label in directions:
            offset = ((deg - heading + 180) % 360 - 180)
            px = bar_x + bar_w // 2 + int(offset * bar_w / 180)
            if bar_x < px < bar_x + bar_w:
                cv2.line(img, (px, bar_y - 10), (px, bar_y + 10),
                         self.COMPASS_COLOR, 1)
                cv2.putText(img, label, (px - 5, bar_y - 2),
                            self.font_small, 0.9, self.COMPASS_COLOR, 1)

        cx = bar_x + bar_w // 2
        cv2.drawMarker(
            img, (cx, bar_y + 12), (0, 255, 255),
            cv2.MARKER_TRIANGLE_UP, 10, 2
        )
        hdg_text = f"{int(heading)}\u00b0"
        cv2.putText(img, hdg_text, (cx - 15, bar_y + 30),
                    self.font, 0.5, self.TEXT_COLOR, 1)

    # ------------------------------------------------------------------
    # Speed + altitude readout
    # ------------------------------------------------------------------

    def _draw_speed_altitude(self, img, nav_cmd, wp_mgr, w, h):
        speed = wp_mgr.drone_speed

        speed_str = f"{speed:.1f}"
        (tw, th), _ = cv2.getTextSize(speed_str, self.font, 1.8, 3)
        sx = w // 2 - tw // 2
        sy = h // 2 - 10
        self._draw_text_bg(img, speed_str, (sx, sy), 1.8, self.TEXT_COLOR,
                           thickness=3)
        cv2.putText(img, "m/s", (sx + tw + 5, sy), self.font, 0.5,
                    (180, 180, 180), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Waypoint info panel — bottom-right, supports person target
    # ------------------------------------------------------------------

    def _draw_waypoint_info(self, img, nav_cmd, wp_mgr, w, h,
                            persons=None, selected_person_id=None):
        # Simplified HUD: omit detailed waypoint/target info panel
        return

    # ------------------------------------------------------------------
    # Action banner (AVOID / STOP / etc.)
    # ------------------------------------------------------------------

    def _draw_action_banner(self, img, nav_cmd, w, h):
        if nav_cmd is None:
            return
        action = nav_cmd.action
        if action == "NAVIGATE":
            return

        color_map = {
            "AVOID_LEFT": self.WARNING_COLOR,
            "AVOID_RIGHT": self.WARNING_COLOR,
            "STOP": self.DANGER_COLOR,
            "HOVER": (255, 0, 255),
            "WAYPOINT_REACHED": self.SAFE_COLOR,
        }
        color = color_map.get(action, self.TEXT_COLOR)

        (tw, th), _ = cv2.getTextSize(action, self.font, 1.0, 2)
        bx = w // 2 - tw // 2 - 10
        by = h - 50
        cv2.rectangle(img, (bx, by - th - 10), (bx + tw + 20, by + 10),
                      (0, 0, 0), -1)
        cv2.rectangle(img, (bx, by - th - 10), (bx + tw + 20, by + 10),
                      color, 2)
        cv2.putText(img, action, (bx + 10, by), self.font, 1.0,
                    color, 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # FPS counter
    # ------------------------------------------------------------------

    def _draw_fps(self, img, fps):
        label = f"FPS: {fps:.0f}"
        h = img.shape[0]
        cv2.putText(img, label, (10, h - 15), self.font_small, 1.0,
                    (0, 255, 0), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _draw_text_bg(self, img, text, org, scale, color, thickness=1):
        (tw, th), _ = cv2.getTextSize(text, self.font, scale, thickness)
        x, y = org
        cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 4),
                      self.TEXT_BG, -1)
        cv2.putText(img, text, (x, y), self.font, scale, color,
                    thickness, cv2.LINE_AA)

    def _draw_badge(self, img, text, org, color):
        (tw, th), _ = cv2.getTextSize(text, self.font, 0.6, 2)
        x, y = org
        cv2.rectangle(img, (x - 5, y - th - 5), (x + tw + 5, y + 5),
                      (30, 30, 30), -1)
        cv2.rectangle(img, (x - 5, y - th - 5), (x + tw + 5, y + 5),
                      color, 1)
        cv2.putText(img, text, (x, y), self.font, 0.6, color,
                    2, cv2.LINE_AA)
