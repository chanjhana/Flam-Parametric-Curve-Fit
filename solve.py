"""
Recover the unknown parameters (theta, M, X) of the parametric curve:

    x = t*cos(theta) - e^{M|t|} * sin(0.3t) * sin(theta) + X
    y = 42 + t*sin(theta) + e^{M|t|} * sin(0.3t) * cos(theta)

for t in (6, 60), given a CSV of (x, y) points on the curve.

Key idea: the equations are a 2D rotation by theta of the vector
(t, r(t)) where r(t) = e^{M|t|} sin(0.3t), then a translation by (X, 42).
Because a rotation is invertible, guessing (theta, X) lets us un-rotate
every point and recover t analytically, so the fit reduces to 3 unknowns.
"""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares

Y0 = 42.0  # known y-translation (the constant in the y-equation)


def load(path="xy_data.csv"):
    df = pd.read_csv(path)
    return df["x"].to_numpy(), df["y"].to_numpy()


def un_rotate(x, y, theta_deg, X):
    """Inverse rotation + translation. u recovers t; v should equal r(t)."""
    th = np.radians(theta_deg)
    dx, dy = x - X, y - Y0
    u = dx * np.cos(th) + dy * np.sin(th)   # = t
    v = -dx * np.sin(th) + dy * np.cos(th)  # = e^{M t} sin(0.3 t)
    return u, v


def make_residuals(x, y):
    def residuals(params):
        theta_deg, M, X = params
        u, v = un_rotate(x, y, theta_deg, X)
        pred = np.exp(M * u) * np.sin(0.3 * u)  # |t| = t since 6 < t < 60
        return v - pred
    return residuals


def solve(x, y):
    residuals = make_residuals(x, y)
    cost = lambda p: np.sum(residuals(p) ** 2)

    bounds = [(0.0, 50.0), (-0.05, 0.05), (0.0, 100.0)]  # theta(deg), M, X
    glob = differential_evolution(
        cost, bounds, seed=42, tol=1e-12, maxiter=2000,
        popsize=40, mutation=(0.5, 1.5), recombination=0.8, polish=True,
    )
    fine = least_squares(residuals, glob.x, method="lm", max_nfev=20000)
    return fine.x, residuals


if __name__ == "__main__":
    x, y = load()
    (theta_deg, M, X), residuals = solve(x, y)
    u, _ = un_rotate(x, y, theta_deg, X)
    res = residuals([theta_deg, M, X])

    print(f"theta = {theta_deg:.6f} deg")
    print(f"M     = {M:.6f}")
    print(f"X     = {X:.6f}")
    print(f"recovered t range : [{u.min():.3f}, {u.max():.3f}]")
    print(f"residual RMSE     : {np.sqrt(np.mean(res**2)):.3e}")
