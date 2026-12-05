"""Tests for the fixed-timestep accumulator (the "piggy bank" of real time).

Each test feeds made-up frame times, so no clock and no window are needed.
"""

import pytest

from app.timestep import MAX_FRAME_TIME, advance

DT = 1 / 60


def run_frames(frame_times: list[float]) -> tuple[int, list[float]]:
    """Feed frames through the accumulator; return total steps and every alpha seen."""
    accumulator = 0.0
    total_steps = 0
    alphas: list[float] = []
    for frame_time in frame_times:
        result = advance(accumulator, frame_time, DT)
        accumulator = result.accumulator
        total_steps += result.steps
        alphas.append(result.alpha)
    return total_steps, alphas


def test_ten_seconds_of_slow_frames_gives_600_steps() -> None:
    """100 frames of 0.1 s (a slow machine at 10 fps) are 10 s, so exactly 600 steps."""
    steps, _ = run_frames([0.1] * 100)
    assert steps == 600


@pytest.mark.parametrize(
    ("label", "frames"),
    [
        ("60 fps", [1 / 60] * 600),
        ("144 fps", [1 / 144] * 1440),
        ("30 fps", [1 / 30] * 300),
        ("uneven", [0.004, 0.021, 0.008, 0.05, 0.017] * 100),
    ],
)
def test_ten_seconds_at_any_frame_rate_gives_600_steps(label: str, frames: list[float]) -> None:
    """Whatever the frame rate, 10 s of real time is 600 steps of game time.

    Frame times like 1/144 s cannot be stored exactly as floats. Without a rounding
    tolerance, 1440 of them give 599 steps instead of 600.
    """
    steps, _ = run_frames(frames)
    assert steps == 600, label


def test_long_freeze_is_capped() -> None:
    """A 2 s freeze counts as only 0.25 s: 15 steps, not 120."""
    result = advance(0.0, 2.0, DT)
    assert MAX_FRAME_TIME == 0.25
    assert result.steps == 15


def test_short_frame_runs_no_step_and_keeps_the_time() -> None:
    """A frame shorter than dt runs no step; its time waits in the accumulator."""
    result = advance(0.0, 0.005, DT)
    assert result.steps == 0
    assert result.accumulator == pytest.approx(0.005)


def test_alpha_is_leftover_over_dt_and_between_0_and_1() -> None:
    """Alpha says how far the screen is between the last two steps."""
    result = advance(0.0, 1.5 * DT, DT)
    assert result.steps == 1
    assert result.alpha == pytest.approx(0.5)

    _, alphas = run_frames([0.004, 0.021, 0.008, 0.05, 0.017] * 20)
    assert all(0.0 <= a < 1.0 for a in alphas)


def test_negative_frame_time_is_rejected() -> None:
    """Time never runs backwards; a negative frame time is a caller bug."""
    with pytest.raises(ValueError):
        advance(0.0, -0.01, DT)
