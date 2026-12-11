#!/usr/bin/env python3
"""Estimate pi by Monte Carlo sampling, with confidence intervals and convergence analysis.

Every method averages random draws whose expected value is pi and reports the standard
error of that average, so each estimate comes with a confidence interval.
"""

import argparse
import math
from statistics import NormalDist

import numpy as np

METHODS = ("hit-or-miss", "mean-value", "antithetic", "control-variate", "stratified")


def quarter_circle(x):
    """4 * sqrt(1 - x^2), whose average over [0, 1] is exactly pi."""
    return 4 * np.sqrt(1 - x * x)


def estimate(method, n, rng):
    """Estimate pi from n samples and return (estimate, standard error).

    n counts evaluations of the integrand (points, for hit-or-miss), so every method
    costs about the same for the same n.
    """
    if n < 4:
        raise ValueError("n must be at least 4")
    if method == "hit-or-miss":
        # A uniform point in the unit square lands inside the quarter circle with chance pi/4.
        x, y = rng.random(n), rng.random(n)
        draws = 4.0 * (x * x + y * y <= 1)
    elif method == "mean-value":
        draws = quarter_circle(rng.random(n))
    elif method == "antithetic":
        # f(x) and f(1 - x) err in opposite directions, so each pair's average varies less.
        x = rng.random(n // 2)
        draws = (quarter_circle(x) + quarter_circle(1 - x)) / 2
    elif method == "control-variate":
        # 4(1 - x^2) rises and falls with the integrand and its mean is known (8/3),
        # so its error in this sample tells us most of the integrand's error.
        x = rng.random(n)
        f, c = quarter_circle(x), 4 * (1 - x * x)
        beta = np.cov(f, c)[0, 1] / c.var(ddof=1)
        draws = f - beta * (c - 8 / 3)
    elif method == "stratified":
        # n/2 equal slices of [0, 1] with two points in each: two, so each slice's spread
        # can be measured, which the standard error needs.
        m = n // 2
        f = quarter_circle((np.arange(m)[:, None] + rng.random((m, 2))) / m)
        return float(f.mean()), math.sqrt(((f[:, 0] - f[:, 1]) ** 2).sum()) / (2 * m)
    else:
        raise ValueError(f"unknown method {method!r}: pick one of {', '.join(METHODS)}")
    return float(draws.mean()), float(draws.std(ddof=1)) / math.sqrt(draws.size)


def interval(estimate, std_error, confidence=0.95):
    """The normal-approximation confidence interval around an estimate."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    return estimate - z * std_error, estimate + z * std_error


def coverage(method, n, runs, rng, confidence=0.95):
    """Share of `runs` independent confidence intervals that contain pi.
    It should come out close to `confidence`."""
    hits = 0
    for _ in range(runs):
        low, high = interval(*estimate(method, n, rng), confidence)
        hits += low <= math.pi <= high
    return hits / runs


def convergence(method, sizes, runs, rng):
    """Root-mean-square error at each sample size over `runs` runs, and the slope of
    log(error) against log(n). The usual Monte Carlo rate is a slope of -1/2."""
    rmse = np.array([math.sqrt(np.mean([(estimate(method, n, rng)[0] - math.pi) ** 2
                                        for _ in range(runs)])) for n in sizes])
    return rmse, float(np.polyfit(np.log(sizes), np.log(rmse), 1)[0])


def running(n, rng):
    """Hit-or-miss after each of n points: the estimate so far and its standard error."""
    x, y = rng.random(n), rng.random(n)
    k = np.arange(1, n + 1)
    p = np.cumsum(x * x + y * y <= 1) / k
    return 4 * p, 4 * np.sqrt(p * (1 - p) / k)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Estimate pi by Monte Carlo sampling.")
    parser.add_argument("-n", type=int, default=1_000_000,
                        help="samples per estimate (default 1,000,000)")
    parser.add_argument("-m", "--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("-c", "--confidence", type=float, default=0.95,
                        help="confidence level of the interval (default 0.95)")
    parser.add_argument("-s", "--seed", type=int, help="seed, for repeatable results")
    args = parser.parse_args(argv)
    if args.n < 4:
        parser.error("-n must be at least 4")
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    rng = np.random.default_rng(args.seed)
    print(f"{'method':<16}{'estimate':>13}{'error':>12}{'std error':>12}"
          f"   {args.confidence * 100:g}% interval")
    for method in METHODS if args.method == "all" else [args.method]:
        est, se = estimate(method, args.n, rng)
        low, high = interval(est, se, args.confidence)
        print(f"{method:<16}{est:13.9f}{est - math.pi:+12.2e}{se:12.2e}   {low:.9f} to {high:.9f}")


if __name__ == "__main__":
    main()
