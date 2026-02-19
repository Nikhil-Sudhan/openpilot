import cv2
import sys
from colorama import Fore, Style, init as colorama_init


class TerminalDisplay:
    """
    Manages the OpenCV window for live video with HUD,
    and prints MAVLink commands to the terminal.
    """

    WINDOW_NAME = "DroneOpenpilot - Live Feed"

    def __init__(self):
        colorama_init()
        self._mouse_click = None
        self._window_created = False

    def create_window(self):
        """Create the OpenCV display window."""
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, 1280, 720)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        self._window_created = True

    def _on_mouse(self, event, x, y, flags, param):
        """Handle mouse click for waypoint selection."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_click = (x, y)

    def get_click(self):
        """Return and clear the last mouse click, or None."""
        click = self._mouse_click
        self._mouse_click = None
        return click

    def show_frame(self, frame):
        """Display a frame in the OpenCV window."""
        if not self._window_created:
            self.create_window()
        cv2.imshow(self.WINDOW_NAME, frame)

    def print_mavlink(self, messages):
        """Print MAVLink command messages to terminal."""
        if not messages:
            return
        print(f"{Fore.GREEN}{'-' * 80}{Style.RESET_ALL}")
        for msg in messages:
            print(msg)

    def print_status(self, wp_mgr, nav_cmd, obstacle_map):
        """Print a compact status line to terminal."""
        wp = wp_mgr.get_active_waypoint()
        action = nav_cmd.action if nav_cmd else "IDLE"

        action_colors = {
            "NAVIGATE": Fore.GREEN,
            "AVOID_LEFT": Fore.YELLOW,
            "AVOID_RIGHT": Fore.YELLOW,
            "STOP": Fore.RED,
            "HOVER": Fore.MAGENTA,
            "WAYPOINT_REACHED": Fore.CYAN,
        }
        ac = action_colors.get(action, Fore.WHITE)

        n_danger = 0
        n_warn = 0
        if obstacle_map:
            n_danger = len([o for o in obstacle_map.obstacles if o.zone == "danger"])
            n_warn = len([o for o in obstacle_map.obstacles if o.zone == "warning"])

        status = (
            f"{Fore.WHITE}[STATUS]{Style.RESET_ALL} "
            f"WP={wp.label or f'WP-{wp.id}'}  "
            f"Dist={nav_cmd.distance_to_wp:.1f}m  "
            f"Alt={wp_mgr.drone_z:.1f}m  "
            f"Spd={wp_mgr.drone_speed:.1f}m/s  "
            f"Hdg={wp_mgr.drone_heading:.0f}deg  "
            f"{ac}Action={action}{Style.RESET_ALL}  "
            f"{Fore.RED}Danger={n_danger}{Style.RESET_ALL}  "
            f"{Fore.YELLOW}Warn={n_warn}{Style.RESET_ALL}"
        )
        sys.stdout.write(f"\r{status}    ")
        sys.stdout.flush()

    def check_key(self):
        """
        Check for key press. Returns the key code, or -1 if none.
        Special keys:
          'q' / ESC -> quit
          'c'       -> clear waypoints
          'r'       -> reset drone position
        """
        return cv2.waitKey(1) & 0xFF

    def destroy(self):
        """Clean up windows."""
        cv2.destroyAllWindows()
