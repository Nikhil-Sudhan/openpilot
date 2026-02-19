import math
import numpy as np
from dataclasses import dataclass

from vision.obstacle_detector import ObstacleMap


@dataclass
class NavigationCommand:
    """Output of the path planner for one cycle."""
    vx: float = 0.0          # Forward velocity (m/s)
    vy: float = 0.0          # Lateral velocity (m/s, right positive)
    vz: float = 0.0          # Vertical velocity (m/s, up positive)
    yaw_rate: float = 0.0    # Yaw rate (deg/s, clockwise positive)
    target_heading: float = 0.0
    distance_to_wp: float = 0.0
    altitude_diff: float = 0.0
    action: str = "NAVIGATE"  # NAVIGATE, AVOID_LEFT, AVOID_RIGHT, HOVER, STOP


class PathPlanner:
    """
    Computes navigation commands by combining waypoint direction
    with obstacle avoidance from the depth map.
    """

    def __init__(
        self,
        max_speed=5.0,
        avoidance_margin=2.0,
        waypoint_reach_radius=1.0,
    ):
        self.max_speed = max_speed
        self.avoidance_margin = avoidance_margin
        self.waypoint_reach_radius = waypoint_reach_radius

    def plan(self, waypoint_mgr, obstacle_map: ObstacleMap, dt: float):
        """
        Produce a NavigationCommand given current waypoint and obstacles.
        Always provides direction when there is depth to travel.
        """
        cmd = NavigationCommand()

        # --- waypoint direction ---
        dist = waypoint_mgr.distance_to_active()
        bearing = waypoint_mgr.bearing_to_active()
        alt_diff = waypoint_mgr.altitude_diff()
        cmd.distance_to_wp = dist
        cmd.altitude_diff = alt_diff
        cmd.target_heading = bearing

        # Check if waypoint reached
        wp = waypoint_mgr.get_active_waypoint()
        if dist < self.waypoint_reach_radius:
            waypoint_mgr.mark_reached(wp.id)
            cmd.action = "WAYPOINT_REACHED"
            cmd.vx = 0.0
            cmd.vy = 0.0
            cmd.vz = 0.0
            return cmd

        # --- obstacle avoidance ---
        avoidance_vy = 0.0
        speed_factor = 1.0

        if obstacle_map is not None and obstacle_map.grid_zones is not None:
            left_depth = obstacle_map.grid_zones[0]
            centre_depth = obstacle_map.grid_zones[1]
            right_depth = obstacle_map.grid_zones[2]

            # If centre is too close, slow down
            if centre_depth > self.avoidance_margin * 0.15:
                speed_factor = max(
                    0.1, 1.0 - (centre_depth / 1.0)
                )

            if obstacle_map.has_danger:
                # Steer away from the side with closer obstacles
                if left_depth > right_depth:
                    avoidance_vy = self.max_speed * 0.6  # Move right
                    cmd.action = "AVOID_RIGHT"
                else:
                    avoidance_vy = -self.max_speed * 0.6  # Move left
                    cmd.action = "AVOID_LEFT"

                # If danger is centred and very close, stop forward
                if centre_depth > 0.85:
                    speed_factor = 0.0
                    cmd.action = "STOP"
            else:
                cmd.action = "NAVIGATE"

        # --- compose final velocities ---
        # Forward speed: proportional to distance, limited by obstacles
        forward_speed = min(self.max_speed, dist * 0.5) * speed_factor

        # Yaw towards waypoint (stronger gain for more accurate heading)
        yaw_rate = np.clip(bearing * 0.9, -45.0, 45.0)

        # Convert bearing into lateral component; blend avoidance so we still bias toward waypoint
        bearing_rad = math.radians(bearing)
        cmd.vx = forward_speed * math.cos(bearing_rad)
        cmd.vy = forward_speed * math.sin(bearing_rad) + avoidance_vy
        cmd.vz = np.clip(alt_diff * 0.3, -2.0, 2.0)
        cmd.yaw_rate = yaw_rate

        # Clamp total speed
        horiz = math.sqrt(cmd.vx ** 2 + cmd.vy ** 2)
        if horiz > self.max_speed:
            scale = self.max_speed / horiz
            cmd.vx *= scale
            cmd.vy *= scale

        return cmd

    def simulate_step(self, waypoint_mgr, cmd: NavigationCommand, dt: float):
        """
        Advance the simulated drone state by one time step.
        Updates the waypoint manager's drone state.
        """
        dt = max(dt, 0.01)
        new_x = waypoint_mgr.drone_x + cmd.vy * dt
        new_y = waypoint_mgr.drone_y + cmd.vx * dt
        new_z = waypoint_mgr.drone_z + cmd.vz * dt
        new_z = max(0.5, new_z)
        new_heading = waypoint_mgr.drone_heading + cmd.yaw_rate * dt
        new_heading = new_heading % 360
        speed = math.sqrt(cmd.vx ** 2 + cmd.vy ** 2 + cmd.vz ** 2)
        waypoint_mgr.update_drone_state(
            new_x, new_y, new_z, new_heading, speed
        )
