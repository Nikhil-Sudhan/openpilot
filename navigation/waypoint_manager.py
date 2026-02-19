import math
import time
from dataclasses import dataclass, field


@dataclass
class Waypoint:
    """A single navigation waypoint."""
    id: int
    x: float            # Relative X (metres, right positive) or longitude
    y: float            # Relative Y (metres, forward positive) or latitude
    z: float            # Altitude in metres (positive = up)
    label: str = ""
    is_default: bool = False
    reached: bool = False
    created_at: float = 0.0

    @property
    def position(self):
        return (self.x, self.y, self.z)


class WaypointManager:
    """
    Manages waypoint queue and visual waypoint selection.

    When no user-clicked waypoint exists, a default waypoint is always
    active so the HUD always shows a direction when there is depth to travel.
    """

    # Default look-ahead distance (m) for the "forward" waypoint when no user WP is set
    DEFAULT_LOOK_AHEAD_M = 50.0

    def __init__(self, default_altitude=5.0):
        self.waypoints: list[Waypoint] = []
        self.current_index = 0
        self._next_id = 1
        self.default_altitude = default_altitude

        # Drone simulated state (local NED-like, but Y-forward, Z-up)
        self.drone_x = 0.0
        self.drone_y = 0.0
        self.drone_z = default_altitude
        self.drone_heading = 0.0   # degrees, 0 = north/forward (+Y)
        self.drone_speed = 0.0

        # Always start with a default "forward" waypoint
        self._ensure_default_waypoint()

    def _ensure_default_waypoint(self):
        """Create default waypoint ahead of current position in heading direction if queue is empty."""
        if not self.waypoints or all(w.reached for w in self.waypoints):
            # Place waypoint ahead of drone in current heading (0 = +Y forward)
            rad = math.radians(self.drone_heading)
            ahead_x = self.drone_x + self.DEFAULT_LOOK_AHEAD_M * math.sin(rad)
            ahead_y = self.drone_y + self.DEFAULT_LOOK_AHEAD_M * math.cos(rad)
            wp = Waypoint(
                id=self._next_id,
                x=ahead_x,
                y=ahead_y,
                z=self.default_altitude,
                label="FORWARD",
                is_default=True,
                created_at=time.time(),
            )
            self._next_id += 1
            self.waypoints.append(wp)
            self.current_index = len(self.waypoints) - 1

    def add_waypoint_from_click(self, click_x, click_y, frame_w, frame_h):
        """
        Convert a click on the video feed into a relative waypoint.
        click_x, click_y: pixel coords of click.
        frame_w, frame_h: frame dimensions.
        Returns the created Waypoint.
        """
        # Map pixel position to relative 3-D offset
        norm_x = (click_x - frame_w / 2) / (frame_w / 2)   # -1 to 1
        norm_y = (frame_h / 2 - click_y) / (frame_h / 2)    # -1 to 1

        # Approximate spatial offset (assumes ~45° FOV, 10m look-ahead)
        offset_x = norm_x * 5.0   # ±5 m lateral
        offset_y = 10.0            # Always 10m forward
        offset_z = self.default_altitude + norm_y * 3.0  # ±3m alt

        # Remove any remaining default waypoints
        self.waypoints = [w for w in self.waypoints if not w.is_default]

        wp = Waypoint(
            id=self._next_id,
            x=self.drone_x + offset_x,
            y=self.drone_y + offset_y,
            z=max(0.5, offset_z),
            label=f"WP-{self._next_id}",
            is_default=False,
            created_at=time.time(),
        )
        self._next_id += 1
        self.waypoints.append(wp)
        self.current_index = len(self.waypoints) - 1
        return wp

    def has_user_waypoint(self):
        """True when at least one non-default, unreached waypoint exists."""
        return any(not w.is_default and not w.reached for w in self.waypoints)

    def get_active_waypoint(self):
        """Return the current active waypoint (never None)."""
        self._ensure_default_waypoint()
        unreached = [w for w in self.waypoints if not w.reached]
        if unreached:
            return unreached[0]
        self._ensure_default_waypoint()
        return self.waypoints[-1]

    def has_user_waypoint(self):
        """True when at least one non-default, unreached waypoint exists."""
        return any(not w.is_default and not w.reached for w in self.waypoints)

    def distance_to_active(self):
        """Euclidean distance from drone to active waypoint."""
        wp = self.get_active_waypoint()
        dx = wp.x - self.drone_x
        dy = wp.y - self.drone_y
        dz = wp.z - self.drone_z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def bearing_to_active(self):
        """Bearing in degrees from drone to active waypoint (0=forward)."""
        wp = self.get_active_waypoint()
        dx = wp.x - self.drone_x
        dy = wp.y - self.drone_y
        angle_rad = math.atan2(dx, dy)  # atan2(east, north)
        bearing = math.degrees(angle_rad) - self.drone_heading
        # Normalise to -180..180
        bearing = (bearing + 180) % 360 - 180
        return bearing

    def altitude_diff(self):
        """Altitude difference to active waypoint (positive = go up)."""
        wp = self.get_active_waypoint()
        return wp.z - self.drone_z

    def mark_reached(self, waypoint_id):
        """Mark a waypoint as reached."""
        for w in self.waypoints:
            if w.id == waypoint_id:
                w.reached = True
                break
        self._ensure_default_waypoint()

    def update_drone_state(self, x, y, z, heading, speed):
        """Update simulated drone position."""
        self.drone_x = x
        self.drone_y = y
        self.drone_z = z
        self.drone_heading = heading
        self.drone_speed = speed

    def clear_waypoints(self):
        """Remove all waypoints and reset to default."""
        self.waypoints.clear()
        self.current_index = 0
        self._ensure_default_waypoint()

    def get_all_waypoints(self):
        """Return list of all waypoints."""
        return list(self.waypoints)
