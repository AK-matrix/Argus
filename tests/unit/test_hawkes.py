"""Tests for the recursive Hawkes intensity estimator."""

from __future__ import annotations

from argus.constants import NS_PER_SECOND
from argus.features.hawkes import HawkesEstimator


def test_intensity_rises_on_burst() -> None:
    """Tightly clustered events push intensity above the baseline."""
    est = HawkesEstimator()
    intensity = 0.0
    for i in range(20):
        intensity = est.update(i * 1_000)  # 20 events, 1 us apart.
    assert intensity > est._mu  # noqa: SLF001 — asserting excitation over baseline.


def test_intensity_decays_with_idle_gap() -> None:
    """A long quiet gap decays intensity back toward the baseline."""
    est = HawkesEstimator()
    for i in range(20):
        est.update(i * 1_000)
    busy = est.intensity()
    idle = est.update(20 * 1_000 + 100 * NS_PER_SECOND)  # 100s later.
    assert idle < busy


def test_first_event_intensity_is_finite() -> None:
    est = HawkesEstimator()
    val = est.update(1_234_567)
    assert val >= est._mu  # noqa: SLF001
    assert val == est._mu + est._alpha  # R == 1 after the first event.
