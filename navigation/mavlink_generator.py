import time
from colorama import Fore, Style

from navigation.path_planner import NavigationCommand
from vision.obstacle_detector import ObstacleMap


class MAVLinkGenerator:
    """
    Generates and prints MAVLink-style commands to terminal.
    Formats output to look like real MAVLink protocol messages.
    """

    # MAVLink message IDs (subset)
    SET_POSITION_TARGET_LOCAL_NED = 84
    COMMAND_LONG = 76
    OBSTACLE_DISTANCE = 330
    HEARTBEAT = 0
    SET_MODE = 11

    def __init__(self, system_id=1, component_id=1):
        self.system_id = system_id
        self.component_id = component_id
        self.seq = 0
        self.command_log = []
        self._last_heartbeat = 0.0

    def _next_seq(self):
        self.seq = (self.seq + 1) % 256
        return self.seq

    def _timestamp(self):
        return f"{time.time():.3f}"

    def _format_header(self, msg_id, msg_name):
        return (
            f"{Fore.CYAN}[MAVLink seq={self._next_seq():03d} "
            f"sys={self.system_id} comp={self.component_id}]{Style.RESET_ALL}"
            f" {Fore.WHITE}{msg_name} (#{msg_id}){Style.RESET_ALL}"
        )

    def generate_heartbeat(self):
        """Periodic heartbeat message."""
        now = time.time()
        if now - self._last_heartbeat < 1.0:
            return None
        self._last_heartbeat = now
        msg = (
            f"{self._format_header(self.HEARTBEAT, 'HEARTBEAT')}"
            f"  type=QUADROTOR autopilot=ARDUPILOT "
            f"mode=GUIDED status=ACTIVE"
        )
        self.command_log.append(msg)
        return msg

    def generate_position_command(self, nav_cmd: NavigationCommand):
        """SET_POSITION_TARGET_LOCAL_NED from navigation command."""
        msg = (
            f"{self._format_header(self.SET_POSITION_TARGET_LOCAL_NED, 'SET_POSITION_TARGET_LOCAL_NED')}\n"
            f"        vx={nav_cmd.vx:+.2f} m/s  vy={nav_cmd.vy:+.2f} m/s  "
            f"vz={nav_cmd.vz:+.2f} m/s  yaw_rate={nav_cmd.yaw_rate:+.1f} deg/s"
        )
        self.command_log.append(msg)
        return msg

    def generate_obstacle_message(self, obstacle_map: ObstacleMap):
        """OBSTACLE_DISTANCE for detected obstacles."""
        if obstacle_map is None or not obstacle_map.obstacles:
            return None

        lines = [
            self._format_header(self.OBSTACLE_DISTANCE, 'OBSTACLE_DISTANCE')
        ]
        for obs in obstacle_map.obstacles[:5]:  # Max 5 per frame
            zone_color = (
                Fore.RED if obs.zone == "danger" else
                Fore.YELLOW if obs.zone == "warning" else
                Fore.GREEN
            )
            lines.append(
                f"        {zone_color}[{obs.zone.upper()}]{Style.RESET_ALL} "
                f"dist={obs.distance:.2f}  angle={obs.angle:+.1f}deg  "
                f"pos=({obs.x},{obs.y})  size={obs.w}x{obs.h}"
            )
        msg = "\n".join(lines)
        self.command_log.append(msg)
        return msg

    def generate_action_command(self, nav_cmd: NavigationCommand):
        """Generate a COMMAND_LONG for special actions."""
        action = nav_cmd.action
        if action == "NAVIGATE":
            return None  # No special command needed

        action_color = {
            "AVOID_LEFT": Fore.YELLOW,
            "AVOID_RIGHT": Fore.YELLOW,
            "STOP": Fore.RED,
            "HOVER": Fore.MAGENTA,
            "WAYPOINT_REACHED": Fore.GREEN,
        }.get(action, Fore.WHITE)

        if action == "WAYPOINT_REACHED":
            cmd_name = "MAV_CMD_NAV_WAYPOINT_REACHED"
        elif action in ("AVOID_LEFT", "AVOID_RIGHT"):
            cmd_name = "MAV_CMD_NAV_OBSTACLE_AVOIDANCE"
        elif action == "STOP":
            cmd_name = "MAV_CMD_NAV_EMERGENCY_HOLD"
        else:
            cmd_name = f"MAV_CMD_{action}"

        msg = (
            f"{self._format_header(self.COMMAND_LONG, 'COMMAND_LONG')}\n"
            f"        {action_color}cmd={cmd_name}  action={action}  "
            f"dist_wp={nav_cmd.distance_to_wp:.2f}m  "
            f"alt_diff={nav_cmd.altitude_diff:+.2f}m{Style.RESET_ALL}"
        )
        self.command_log.append(msg)
        return msg

    def generate_all(self, nav_cmd: NavigationCommand, obstacle_map: ObstacleMap):
        """Generate all relevant commands for a single cycle and return as list of strings."""
        messages = []

        hb = self.generate_heartbeat()
        if hb:
            messages.append(hb)

        pos = self.generate_position_command(nav_cmd)
        if pos:
            messages.append(pos)

        obs = self.generate_obstacle_message(obstacle_map)
        if obs:
            messages.append(obs)

        act = self.generate_action_command(nav_cmd)
        if act:
            messages.append(act)

        return messages

    def get_recent_log(self, n=10):
        """Return the last n command strings."""
        return self.command_log[-n:]
