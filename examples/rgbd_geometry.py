"""Educational RGB-D geometry example; no original detector code or images.

A synthetic camera produces a few labelled pixels. The known floor level and
pixel labels are demo inputs, not available to the actual robot as ground truth.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def backproject(pixels, depth, camera):
    """Optical frame: right, down, forward. Depth is optical-axis distance."""
    uv = np.asarray(pixels, dtype=float)
    z = np.asarray(depth, dtype=float)
    valid = np.isfinite(z) & (z > 0)
    u, v = uv[valid].T
    z = z[valid]
    return np.column_stack(((u-camera.cx)*z/camera.fx,
                            (v-camera.cy)*z/camera.fy, z))


def low_points(points, rotation, translation, floor_z, min_height, max_height):
    """Transform to robot coordinates and retain points just above the floor."""
    robot_points = points @ np.asarray(rotation).T + translation
    height = robot_points[:, 2] - floor_z
    return robot_points[(min_height <= height) & (height <= max_height)]


def demo():
    camera = Intrinsics(200, 200, 100, 100)
    # Synthetic aligned depth samples: floor, ball surface, tall object.
    pixels = [(100, 180), (95, 167), (105, 167), (100, 100)]
    depth = [2.0, 2.0, 2.0, 2.0]
    # Optical right/down/forward -> robot forward/left/up.
    rotation = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    candidates = low_points(backproject(pixels, depth, camera), rotation,
                            [0, 0, .8], 0, .05, .25)
    print("Retained 3-D points (robot frame, m):", np.round(candidates, 3).tolist())
    print("Demo surface centroid:", np.round(candidates.mean(axis=0), 3).tolist())
    return candidates


if __name__ == "__main__":
    demo()
