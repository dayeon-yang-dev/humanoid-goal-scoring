"""Educational example of the geometry and conservative readiness check.

All observations, margins and acceptance ranges below are synthetic demo
inputs. No competition parameters, policy weights or robot commands included.
"""
from math import atan2, cos, sin, sqrt
import numpy as np


def heading_frame(yaw):
    """Columns are forward and left axes expressed in world coordinates."""
    return np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])


def alignment_pose(ball_world, aim_world, target_local):
    """Invert the desired ball offset to determine a pelvis target."""
    direction = np.asarray(aim_world) - ball_world
    if np.linalg.norm(direction) == 0:
        raise ValueError("Aim and ball must differ")
    yaw = atan2(direction[1], direction[0])
    return np.asarray(ball_world) - heading_frame(yaw) @ target_local, yaw


def estimate_ball(samples, outlier_radius):
    """Robust median and approximate radial standard error from MAD."""
    points = np.asarray(samples, dtype=float)
    if not len(points):
        raise ValueError("No samples")
    center = np.median(points, axis=0)
    points = points[np.linalg.norm(points-center, axis=1) <= outlier_radius]
    if len(points) < 3:
        raise ValueError("Not enough consistent observations")
    center = np.median(points, axis=0)
    mad = np.median(np.abs(points-center), axis=0)
    sem = 1.2533 * 1.4826 * np.linalg.norm(mad) / sqrt(len(points))
    return center, sem, len(points)


def inside_envelope(ball_world, robot_xy, yaw, bounds, uncertainty, base_margin=.01):
    local = heading_frame(yaw).T @ (ball_world - robot_xy)
    low, high = np.asarray(bounds, dtype=float)
    margin = uncertainty + base_margin
    return bool(np.all(local >= low + margin) and np.all(local <= high - margin)), local


def demo():
    # Independent artificial scene and toy bounds; not the trained policy's envelope.
    samples = [[2.00, 1.00], [2.01, .99], [1.99, 1.01], [2.0, 1.02], [2.6, 1.8]]
    ball, uncertainty, count = estimate_ball(samples, .08)
    pose, yaw = alignment_pose(ball, [4.0, 1.0], [.45, -.10])
    bounds = ([.35, -.20], [.55, .0])
    ok, local = inside_envelope(ball, pose, yaw, bounds, uncertainty)
    edge_ok, _ = inside_envelope(ball, pose-heading_frame(yaw) @ [.10, 0],
                                  yaw, bounds, uncertainty)
    print(f"Retained {count} samples; median={ball.round(3)}, uncertainty={uncertainty:.4f} m")
    print(f"Target robot position={pose.round(3)}; local ball={local.round(3)}")
    print(f"Aligned: {ok}; near envelope edge: {edge_ok}")
    return ok, edge_ok


if __name__ == "__main__":
    demo()
