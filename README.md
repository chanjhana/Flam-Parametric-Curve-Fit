# Parametric Curve Parameter Recovery

Recover the three unknowns of a parametric curve from a set of points sampled along it.

## The curve

```
x = t*cos(theta) - e^{M|t|} * sin(0.3t) * sin(theta) + X
y = 42 + t*sin(theta) + e^{M|t|} * sin(0.3t) * cos(theta)
```

Unknowns and their given ranges:

| Param | Range |
|-------|-------|
| theta | 0 deg to 50 deg |
| M     | -0.05 to 0.05 |
| X     | 0 to 100 |

Parameter range: `6 < t < 60`. Input: `xy_data.csv` (1500 points).

## Result

```
theta = 30 deg   (pi/6)
M     = 0.03
X     = 55
```

Residual RMSE sits at the float32 noise floor of the CSV (~1e-5), and the mean L1
distance between the recovered curve and the data is ~2e-5. Effectively an exact fit.

### Desmos LaTeX

```
\left(t*\cos(0.523599)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(0.523599)+55,42+t*\sin(0.523599)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(0.523599)\right)
```

Domain: `6 <= t <= 60`. Here `0.523599` rad = 30 deg.


## Desmos verification
![desmos verification](desmos_verification.png)
Equation plotted in Desmos with the raw data overlaid as a scatter, confirming the fit.

## Approach

The trick is to notice the equations are a rotation, not a tangle of unrelated terms.

**Step 1: collapse the exponential term.** Since `6 < t < 60`, we always have `|t| = t`.
Define a single scalar function of `t`:

```
r(t) = e^{Mt} * sin(0.3t)
```

**Step 2: read the structure as a rotation.** Rewrite the two equations:

```
x - X    =  t*cos(theta) - r*sin(theta)
y - 42   =  t*sin(theta) + r*cos(theta)
```

That is exactly a 2D rotation by `theta` applied to the vector `(t, r(t))`, followed
by a translation of `(X, 42)`. The `42` is a known constant, so the only unknown
translation is `X`.

```
[ x - X  ]   [ cos(theta)  -sin(theta) ] [ t    ]
[ y - 42 ] = [ sin(theta)   cos(theta) ] [ r(t) ]
```

**Step 3: invert it.** A rotation is invertible, so if we guess `theta` and `X`
we can un-rotate every point:

```
u = (x - X)*cos(theta) + (y - 42)*sin(theta)   ->  recovers t
v = -(x - X)*sin(theta) + (y - 42)*cos(theta)  ->  should equal r(t)
```

This is what makes the problem tractable. Naively each of the 1500 points carries
its own unknown `t`, which is 1503 unknowns. But once `theta` and `X` are fixed,
`t = u` falls out analytically for every point. The fit collapses to just three
numbers.

**Step 4: fit three parameters.** For the correct `theta` and `X`, the un-rotated
points `(u, v)` land exactly on the clean curve `v = e^{Mt} sin(0.3t)`. For wrong
values they scatter. So the objective is simply:

```
minimize  sum_i ( v_i - e^{M*u_i} * sin(0.3*u_i) )^2   over (theta, M, X)
```

Solved in two stages:

1. `differential_evolution` for a global search inside the given bounds (robust to
   local minima).
2. `least_squares` (Levenberg-Marquardt) to polish to full precision.

**Step 5: validate.** Two independent checks confirm the fit:

- Recovered `t` values fall in `[6.05, 60.0]`, inside the required `(6, 60)`.
- The un-rotated points collapse onto `r(t)` (right panel below), the visual
  signature that `theta` and `X` are correct.

![fit verification](fit_verification.png)

Left: fitted curve threaded through all 1500 points. Right: un-rotated points
landing on `e^{Mt} sin(0.3t)`.

## Run it

```bash
pip install numpy pandas scipy matplotlib
python solve.py
```

## Files

- `solve.py` - parameter recovery (rotation inverse + two-stage optimization)
- `xy_data.csv` - input points
- `fit_verification.png` - diagnostic plots
