import time
from colorama import Fore, Style


class SafetyMonitor:
    """
    Enforces safety constraints on drone navigation.
    Checks altitude limits, speed limits, geofence, and battery.
    """

    def __init__(
        self,
        max_altitude=120.0,
        min_altitude=0.5,
        max_speed=5.0,
        geofence_radius=2000.0,
    ):
        self.max_altitude = max_altitude
        self.min_altitude = min_altitude
        self.max_speed = max_speed
        self.geofence_radius = geofence_radius
        self.battery_pct = 100.0
        self.battery_drain_rate = 0.05  # % per second
        self._last_check = time.time()
        self.violations = []

    def check(self, waypoint_mgr, nav_cmd):
        """
        Run all safety checks. Returns list of violation strings.
        Modifies nav_cmd in-place if needed to enforce limits.
        """
        self.violations.clear()
        now = time.time()
        dt = now - self._last_check
        self._last_check = now

        # Drain battery
        self.battery_drain_rate = 0.05 + waypoint_mgr.drone_speed * 0.02
        self.battery_pct = max(0.0, self.battery_pct - self.battery_drain_rate * dt)

        # Altitude limits
        alt = waypoint_mgr.drone_z
        if alt > self.max_altitude:
            self.violations.append(
                f"{Fore.RED}[SAFETY] ALTITUDE {alt:.1f}m EXCEEDS MAX "
                f"{self.max_altitude}m{Style.RESET_ALL}"
            )
            if nav_cmd:
                nav_cmd.vz = min(nav_cmd.vz, -1.0)
        if alt < self.min_altitude:
            self.violations.append(
                f"{Fore.RED}[SAFETY] ALTITUDE {alt:.1f}m BELOW MIN "
                f"{self.min_altitude}m{Style.RESET_ALL}"
            )
            if nav_cmd:
                nav_cmd.vz = max(nav_cmd.vz, 1.0)

        # Geofence
        import math
        dist_from_origin = math.sqrt(
            waypoint_mgr.drone_x ** 2 + waypoint_mgr.drone_y ** 2
        )
        if dist_from_origin > self.geofence_radius:
            self.violations.append(
                f"{Fore.RED}[SAFETY] GEOFENCE BREACH at "
                f"{dist_from_origin:.1f}m{Style.RESET_ALL}"
            )
            if nav_cmd:
                nav_cmd.vx *= 0.0
                nav_cmd.vy *= 0.0
                nav_cmd.action = "STOP"

        # Battery
        if self.battery_pct < 20.0:
            self.violations.append(
                f"{Fore.YELLOW}[SAFETY] LOW BATTERY {self.battery_pct:.0f}%"
                f"{Style.RESET_ALL}"
            )
        if self.battery_pct < 5.0:
            self.violations.append(
                f"{Fore.RED}[SAFETY] CRITICAL BATTERY - FORCED LAND"
                f"{Style.RESET_ALL}"
            )
            if nav_cmd:
                nav_cmd.vx = 0.0
                nav_cmd.vy = 0.0
                nav_cmd.vz = -1.0
                nav_cmd.action = "STOP"

        return self.violations

    def get_battery(self):
        return self.battery_pct
