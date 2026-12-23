"""Projected-gravity estimation on a synthetic IMU stream.

This small complementary-filter example uses Euler integration instead of
the production walker's Rodrigues rotation and trapezoidal gyro integration.
It does not run a policy or send actuation commands.
"""
import numpy as np


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("Invalid vector")
    return vector / length


def update_gravity(gravity, gyro, acceleration, dt, alpha=.02):
    """Predict body-frame gravity from angular velocity, correct when plausible."""
    prediction = unit(gravity - dt*np.cross(gyro, gravity))
    a = np.asarray(acceleration, dtype=float)
    # Acceleration measures specific force: gravity points opposite when still.
    if abs(np.linalg.norm(a)-9.81) < .6:
        prediction = unit((1-alpha)*prediction - alpha*unit(a))
    return prediction


def demo():
    # Synthetic robot pitches +20 degrees about body y over one second.
    g = np.array([0., 0., -1.])
    for t in np.linspace(.01, 1, 100):
        theta = np.deg2rad(20*t)
        reference = np.array([np.sin(theta), 0, -np.cos(theta)])
        g = update_gravity(g, [0, np.deg2rad(20), 0], -9.81*reference, .01)
    tilt = float(np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
    print(f"Estimated gravity={g.round(4)}; pitch={tilt:.2f} deg (synthetic truth 20 deg)")
    return tilt


if __name__ == "__main__":
    demo()
