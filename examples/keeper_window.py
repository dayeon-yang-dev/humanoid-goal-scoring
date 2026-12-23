"""Educational periodic tracking + shot-window selection on synthetic data.

Input samples stand for observed goalkeeper positions. No field geometry,
actual LiDAR processing, competition calibration or kick controller is included.
"""
import numpy as np


def fit_period(times, positions, periods):
    """Grid-search candidate periods, solve linear least squares for each."""
    t = np.asarray(times, dtype=float)
    x = np.asarray(positions, dtype=float)
    if len(t) < 4 or len(t) != len(x):
        raise ValueError("Need matched observations")
    candidates = []
    for period in periods:
        omega = 2*np.pi/period
        features = np.column_stack((np.ones_like(t), np.sin(omega*t), np.cos(omega*t)))
        coef = np.linalg.lstsq(features, x, rcond=None)[0]
        mse = np.mean((features @ coef - x)**2)
        candidates.append((mse, float(period), coef))
    return min(candidates, key=lambda candidate: candidate[0])


def predict(t, period, coef):
    angle = 2*np.pi*np.asarray(t)/period
    center, sine, cosine = coef
    return center + sine*np.sin(angle) + cosine*np.cos(angle)


def choose_window(now, crossing_x, arrival_windows, clearance, period, coef):
    """Score launch times by the fraction of sampled crossings that stay clear."""
    best_time, best_score = now, -1.0
    for launch in np.linspace(now, now+period, 81):
        results = []
        for start, end in arrival_windows:
            times = launch + np.linspace(start, end, 21)
            results.append(np.all(abs(predict(times, period, coef)-crossing_x) >= clearance))
        score = float(np.mean(results))
        if score > best_score:
            best_time, best_score = float(launch), score
    return best_time, best_score


def demo():
    rng = np.random.default_rng(18)
    times = np.linspace(0, 8, 81)
    positions = 2 + 1.2*np.sin(2*np.pi*times/3.4 + .4) + rng.normal(0, .02, times.size)
    mse, period, coef = fit_period(times, positions, np.arange(2, 5.01, .02))
    launch, score = choose_window(8., 1., [(.5, .8), (.6, .9), (.7, 1.)],
                                  .35, period, coef)
    print(f"Fitted period={period:.2f} s; RMS={mse**.5:.3f} m")
    print(f"Suggested wait={launch-8:.2f} s; clear sampled windows={score:.0%}")
    return period, score


if __name__ == "__main__":
    demo()
