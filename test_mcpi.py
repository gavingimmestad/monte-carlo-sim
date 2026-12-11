import math

import numpy as np
import pytest

import mcpi


def rng(seed=1):
    return np.random.default_rng(seed)


@pytest.mark.parametrize("method", mcpi.METHODS)
def test_each_estimate_lands_within_four_standard_errors_of_pi(method):
    est, se = mcpi.estimate(method, 100_000, rng())
    assert se > 0
    assert abs(est - math.pi) < 4 * se


def test_the_standard_error_halves_when_n_quadruples():
    small = mcpi.estimate("hit-or-miss", 10_000, rng())[1]
    big = mcpi.estimate("hit-or-miss", 40_000, rng())[1]
    assert big / small == pytest.approx(0.5, rel=0.05)


def test_variance_reduction_beats_plain_sampling():
    se = {method: mcpi.estimate(method, 100_000, rng())[1] for method in mcpi.METHODS}
    assert se["mean-value"] < se["hit-or-miss"]
    for method in ("antithetic", "control-variate", "stratified"):
        assert se[method] < se["mean-value"], method


@pytest.mark.parametrize("method", [m for m in mcpi.METHODS if m != "stratified"])
def test_95_percent_intervals_contain_pi_about_95_percent_of_the_time(method):
    assert 0.92 <= mcpi.coverage(method, 2_000, 500, rng()) <= 0.98


def test_stratified_intervals_run_narrow():
    # Its leftover variance sits in the few slices next to x = 1, where the curve is
    # vertical, and each slice's spread is judged from two points (see the README).
    assert 0.85 <= mcpi.coverage("stratified", 2_000, 500, rng()) < 0.95


def test_plain_sampling_converges_at_one_over_root_n_and_stratified_faster():
    sizes = [100, 1_000, 10_000]
    assert -0.6 < mcpi.convergence("hit-or-miss", sizes, 60, rng())[1] < -0.4
    assert mcpi.convergence("stratified", sizes, 60, rng())[1] < -1.2


def test_the_interval_is_symmetric_and_widens_with_confidence():
    low, high = mcpi.interval(3.0, 0.1)
    assert high - 3.0 == pytest.approx(3.0 - low) == pytest.approx(0.196, abs=1e-3)
    wide_low, wide_high = mcpi.interval(3.0, 0.1, 0.99)
    assert wide_low < low and wide_high > high


def test_the_running_estimate_ends_on_the_single_estimate():
    est, se = mcpi.running(10_000, rng())
    assert est.shape == se.shape == (10_000,)
    assert est[-1] == pytest.approx(mcpi.estimate("hit-or-miss", 10_000, rng())[0])


def test_the_same_seed_gives_the_same_answer():
    assert mcpi.estimate("antithetic", 1_000, rng(7)) == mcpi.estimate("antithetic", 1_000, rng(7))


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        mcpi.estimate("hit-or-miss", 3, rng())
    with pytest.raises(ValueError):
        mcpi.estimate("guess", 1_000, rng())
    with pytest.raises(ValueError):
        mcpi.interval(3.0, 0.1, 1.5)


def test_the_command_line_prints_every_method(capsys):
    mcpi.main(["-n", "1000", "-s", "1"])
    out = capsys.readouterr().out
    for method in mcpi.METHODS:
        assert method in out
    assert "95% interval" in out
