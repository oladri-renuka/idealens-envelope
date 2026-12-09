"""Reference values are the worked examples printed in Newcombe (1998a, 1998b)."""
import pytest

from envelope.stats import equivalent, newcombe_diff, wilson


@pytest.mark.parametrize("k,n,lo,hi", [
    (81, 263, 0.2553, 0.3662),   # Newcombe 1998a, Table I, method 3
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0, 0.1611),
    (1, 29, 0.0061, 0.1718),
])
def test_wilson_matches_newcombe_1998a(k, n, lo, hi):
    a, b = wilson(k, n)
    assert a == pytest.approx(lo, abs=1e-4)
    assert b == pytest.approx(hi, abs=1e-4)


@pytest.mark.parametrize("k1,n1,k2,n2,lo,hi", [
    (56, 70, 48, 80, 0.0524, 0.3339),   # Newcombe 1998b, Table II, method 10
    (9, 10, 3, 10, 0.1705, 0.8090),
    (6, 7, 2, 7, 0.0582, 0.8062),       # small-n case; value from statsmodels confint_proportions_2indep(method="newcomb")
    (5, 56, 0, 29, -0.0381, 0.1926),
])
def test_newcombe_matches_newcombe_1998b(k1, n1, k2, n2, lo, hi):
    _, a, b = newcombe_diff(k1, n1, k2, n2)
    assert a == pytest.approx(lo, abs=1e-4)
    assert b == pytest.approx(hi, abs=1e-4)


def test_equivalence_needs_whole_interval_inside_margin():
    ok, *_ = equivalent(1821, 1830, 597, 600, margin=0.015)   # 99.5% vs 99.5%: tight, inside 1.5 pts
    assert ok
    ok, *_ = equivalent(1821, 1830, 570, 600, margin=0.015)   # 99.5% vs 95.0%: outside
    assert not ok
