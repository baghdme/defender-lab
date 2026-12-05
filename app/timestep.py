"""The fixed-timestep accumulator: turns real frame times into whole simulation steps.

Real frames come at any rate (144 fps, 20 fps, uneven). The simulation must always
advance in fixed slices of `dt`. Each frame, the real time that passed goes into an
accumulator (a "piggy bank" of time); every whole `dt` in it pays for one step, and the
remainder waits for the next frame.

This module uses no clock and no pygame, so tests can feed it made-up frame times.
"""

from dataclasses import dataclass

MAX_FRAME_TIME = 0.25
"""Longest frame counted, in seconds. A longer freeze (a breakpoint, a dragged window)
is treated as 0.25 s so the game does not lock up trying to catch up."""

_EPSILON = 1e-9
"""Tolerance for float rounding, in seconds. Frame times such as 1/144 s cannot be stored
exactly, so 1440 of them add up to slightly less than 10 s; without this tolerance the
last step is lost (599 steps instead of 600)."""


@dataclass(frozen=True, slots=True)
class Advance:
    """What one frame should do.

    Attributes:
        steps: How many times to call `step()` this frame.
        accumulator: Real time still owed to the simulation, in seconds. Pass it to
            the next call.
        alpha: How far the screen is between the last two steps, from 0 to just
            under 1. Used for interpolation when drawing.
    """

    steps: int
    accumulator: float
    alpha: float


def advance(
    accumulator: float, frame_time: float, dt: float, max_frame_time: float = MAX_FRAME_TIME
) -> Advance:
    """Add one frame's real time to the accumulator and work out the steps to run.

    Args:
        accumulator: Time carried over from the previous frame, in seconds.
        frame_time: Real time the last frame took, in seconds.
        dt: Simulation time per step, in seconds.
        max_frame_time: Longest frame counted; longer frames are capped to this.

    Returns:
        The number of steps to run, the new accumulator, and alpha.

    Raises:
        ValueError: If `frame_time` is negative.
    """
    if frame_time < 0:
        raise ValueError(f"frame_time must not be negative, got {frame_time}")

    total = accumulator + min(frame_time, max_frame_time)
    steps = int((total + _EPSILON) // dt)
    remainder = max(0.0, total - steps * dt)
    alpha = min(remainder / dt, 1.0 - _EPSILON)
    return Advance(steps=steps, accumulator=remainder, alpha=alpha)
