import cv2
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Obstacle:
    """A single detected obstacle."""
    x: int              # Centre x in image coords
    y: int              # Centre y in image coords
    w: int              # Bounding box width
    h: int              # Bounding box height
    distance: float     # Relative depth (0=far, 1=close)
    zone: str           # "danger", "warning", or "safe"
    angle: float = 0.0  # Angle from centre of frame (degrees)


@dataclass
class ObstacleMap:
    """Full obstacle analysis of a single frame."""
    obstacles: list = field(default_factory=list)
    danger_mask: np.ndarray = None
    warning_mask: np.ndarray = None
    safe_mask: np.ndarray = None
    closest_distance: float = 0.0
    closest_angle: float = 0.0
    has_danger: bool = False
    grid_zones: np.ndarray = None  # 3-row grid: left, centre, right


class ObstacleDetector:
    """Detects and classifies obstacles from depth maps."""

    def __init__(
        self,
        danger_threshold=0.75,
        warning_threshold=0.45,
        min_obstacle_area=1500,
    ):
        self.danger_threshold = danger_threshold
        self.warning_threshold = warning_threshold
        self.min_obstacle_area = min_obstacle_area

    def detect(self, depth_map):
        """
        Analyse a normalised depth map and return obstacle information.
        depth_map: float32 (H, W), values 0 (far) to 1 (close).
        """
        h, w = depth_map.shape

        # Build zone masks
        danger_mask = (depth_map >= self.danger_threshold).astype(np.uint8)
        warning_mask = (
            (depth_map >= self.warning_threshold)
            & (depth_map < self.danger_threshold)
        ).astype(np.uint8)
        safe_mask = (depth_map < self.warning_threshold).astype(np.uint8)

        # Find obstacle contours in the danger zone
        obstacles = []
        contours, _ = cv2.findContours(
            danger_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_obstacle_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw // 2, by + bh // 2
            region = depth_map[by:by + bh, bx:bx + bw]
            dist = float(np.mean(region))
            angle = ((cx - w / 2) / (w / 2)) * 45.0  # ±45° FOV approx
            obstacles.append(Obstacle(
                x=cx, y=cy, w=bw, h=bh,
                distance=dist, zone="danger", angle=angle,
            ))

        # Also find warning-zone blobs
        w_contours, _ = cv2.findContours(
            warning_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in w_contours:
            area = cv2.contourArea(cnt)
            if area < self.min_obstacle_area * 2:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw // 2, by + bh // 2
            region = depth_map[by:by + bh, bx:bx + bw]
            dist = float(np.mean(region))
            angle = ((cx - w / 2) / (w / 2)) * 45.0
            obstacles.append(Obstacle(
                x=cx, y=cy, w=bw, h=bh,
                distance=dist, zone="warning", angle=angle,
            ))

        # 3-column grid analysis (left / centre / right)
        third = w // 3
        grid = np.zeros(3, dtype=np.float32)
        grid[0] = float(np.mean(depth_map[:, :third]))
        grid[1] = float(np.mean(depth_map[:, third:2 * third]))
        grid[2] = float(np.mean(depth_map[:, 2 * third:]))

        closest_dist = 0.0
        closest_angle = 0.0
        has_danger = len([o for o in obstacles if o.zone == "danger"]) > 0
        if obstacles:
            closest = max(obstacles, key=lambda o: o.distance)
            closest_dist = closest.distance
            closest_angle = closest.angle

        return ObstacleMap(
            obstacles=obstacles,
            danger_mask=danger_mask * 255,
            warning_mask=warning_mask * 255,
            safe_mask=safe_mask * 255,
            closest_distance=closest_dist,
            closest_angle=closest_angle,
            has_danger=has_danger,
            grid_zones=grid,
        )
