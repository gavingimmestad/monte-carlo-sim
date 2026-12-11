# monte-carlo-sim

Estimating π by Monte Carlo sampling. Five estimators each come with a confidence
interval. The analysis measures how fast each one converges and how often its intervals
actually contain π.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/points-dark.png">
  <img alt="1,000 random points in the unit square: 793 land inside the quarter circle, so 4 × 793 / 1,000 = 3.172" src="figures/points-light.png" width="720">
</picture>

## Run it

```
pip install -r requirements.txt
python mcpi.py -s 2026
```

```
method               estimate       error   std error   95% interval
hit-or-miss       3.141236000   -3.57e-04    1.64e-03   3.138016892 to 3.144455108
mean-value        3.142190079   +5.97e-04    8.92e-04   3.140441078 to 3.143939079
antithetic        3.142033213   +4.41e-04    4.68e-04   3.141115172 to 3.142951254
control-variate   3.141564515   -2.81e-05    1.61e-04   3.141248607 to 3.141880423
stratified        3.141592658   +4.22e-09    6.54e-09   3.141592645 to 3.141592671
```

| Option | Default | |
|---|---|---|
| `-n` | 1,000,000 | samples per estimate |
| `-m`, `--method` | `all` | one of the five methods below |
| `-c`, `--confidence` | 0.95 | confidence level of the interval |
| `-s`, `--seed` | random | seed the generator, for repeatable results |

`python report.py` reruns every experiment below, prints the tables and redraws the
figures. It takes about a minute.

## Five ways to estimate π

Each method averages random draws whose expected value is exactly π. Here n counts
evaluations of the integrand, or points for hit-or-miss, so every method costs about the
same for the same n. The last four integrate f(x) = 4√(1 − x²), whose average over
[0, 1] is π.

| Method | One draw | Why it varies less |
|---|---|---|
| hit-or-miss | 4 if a random point in the unit square lands inside the quarter circle, else 0 | It doesn't: this is the baseline. The hit rate is π/4. |
| mean-value | f(x) at a random x | Each draw is the curve's height, not just a yes or a no. |
| antithetic | the average of f(x) and f(1 − x) | f falls as x rises, so the errors at x and 1 − x partly cancel. |
| control-variate | f(x) − β (c(x) − 8/3), with c(x) = 4(1 − x²) | c moves with f and its mean is known exactly, so c's error in the sample cancels most of f's. β is fitted from the same sample. |
| stratified | f at two random points in each of n/2 equal slices of [0, 1] | No part of [0, 1] is ever over- or under-sampled. |

## Confidence intervals

An estimate is the mean of its draws, so its standard error is their standard deviation
over √n. For stratified sampling it comes from the spread inside each slice, which is
why each slice gets two points. The interval is the estimate ± z standard errors, with
z = 1.96 for 95%. The one assumption is that the estimate is normally distributed, and
coverage tests it: across many runs, a 95% interval should contain π 95% of the time.

Share of 1,000 95% intervals that contain π:

| Method | n = 100 | n = 1,000 | n = 10,000 | n = 100,000 |
|---|---|---|---|---|
| hit-or-miss | 94.7% | 95.2% | 94.6% | 94.5% |
| mean-value | 95.8% | 95.3% | 94.7% | 95.3% |
| antithetic | 93.8% | 94.3% | 95.8% | 94.4% |
| control-variate | 91.9% | 94.3% | 94.5% | 94.1% |
| stratified | 90.0% | 92.6% | 93.2% | 94.7% |

With 1,000 runs, a share is good to about ±1.4 points, so most of these are 95%. Two
fall short, for different reasons:

- **Control variate at n = 100**: two small effects add up. β is fitted from the same
  100 points it corrects, which makes the estimate look surer than it is. With β fixed
  in advance, coverage rises to 93.9%. The rest is skew: the corrected draws have a long
  tail (skewness −2), and 100 of them aren't quite enough for the normal approximation.
  By n = 1,000 both effects are gone.
- **Stratified, until n is large**: f is vertical at x = 1, so most of stratified
  sampling's remaining error sits in the few slices next to it. Each slice's spread is
  judged from just two points, and when the total rests on so few of them, a 95%
  interval comes out too narrow. The error itself is tiny, but its interval
  undersells it.

## Convergence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/running-dark.png">
  <img alt="The hit-or-miss estimate swings between 2.8 and 3.4 over the first hundred points, then settles onto π inside a narrowing 95% confidence band" src="figures/running-light.png" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/convergence-dark.png">
  <img alt="Error against sample size on log-log axes: four methods fall in parallel lines at slope -1/2, stratified falls at slope -3/2" src="figures/convergence-light.png" width="720">
</picture>

Root-mean-square error over 100 runs:

| Method | n = 100 | n = 1,000,000 | Slope of log error on log n |
|---|---|---|---|
| hit-or-miss | 1.5e-01 | 1.7e-03 | -0.50 |
| mean-value | 7.7e-02 | 9.5e-04 | -0.48 |
| antithetic | 4.7e-02 | 5.0e-04 | -0.51 |
| control-variate | 1.6e-02 | 1.6e-04 | -0.50 |
| stratified | 3.4e-03 | 5.8e-09 | -1.45 |

- **Four methods fall at the textbook rate**, slope −1/2: ten times the accuracy costs a
  hundred times the samples. Variance reduction shifts the line down but keeps the slope.
  The control variate's error is 10 times smaller than hit-or-miss at every n, which is
  worth 100 times the samples.
- **Stratified sampling breaks the rate.** With one slice per pair of points, each
  slice's error shrinks with its width, and the error falls as n^(−3/2). At a million
  samples it is five orders of magnitude ahead. This only works so well because the
  problem is one-dimensional. In d dimensions the rate is n^(−1/2 − 1/d), so the
  advantage fades as d grows.

## Layout

| File | |
|---|---|
| `mcpi.py` | the estimators, intervals, coverage and convergence experiments, and the command line |
| `report.py` | runs the experiments and draws `figures/` (needs matplotlib) |
| `test_mcpi.py` | pytest suite |

## Tests

```
python -m pytest
```

The tests check that each estimate lands within four standard errors of π. They also
check that the standard error halves when n quadruples, that each variance reduction
beats plain sampling, and that intervals cover π about 95% of the time, except for
stratified sampling's known shortfall. Last, they fit the convergence slopes: −1/2 for
hit-or-miss and steeper than −1.2 for stratified. Every test is seeded, so results
repeat exactly.

## License

MIT
