"""Interpolation: positions to draw between the last two simulation states.

The simulation advances 60 times a second; the screen may draw more often. Each frame
is drawn `alpha` of the way from the previous state to the current one, so motion looks
smooth on any screen. This only affects drawing; the simulation never sees these
in-between positions.
"""

import dataclasses

from sim.state import Body, State
from sim.vec2 import Vec2


def lerp(a: Vec2, b: Vec2, t: float) -> Vec2:
    """Return the point `t` of the way from `a` to `b` (0 gives `a`, 1 gives `b`)."""
    return a + (b - a) * t


def _between(prev: Body, curr: Body, alpha: float) -> Body:
    """Return `curr` with its position moved back to `alpha` of the way from `prev`."""
    return dataclasses.replace(curr, pos=lerp(prev.pos, curr.pos, alpha))


def interpolate(prev: State, curr: State, alpha: float) -> State:
    """Return a state for drawing only, with every position between `prev` and `curr`.

    The result is not a real simulation state: never pass it to `step()`.

    Args:
        prev: The state before the latest step.
        curr: The state after the latest step.
        alpha: How far between them to draw, from 0 (prev) to 1 (curr).
    """
    return dataclasses.replace(
        curr,
        ball=_between(prev.ball, curr.ball, alpha),
        attacker=_between(prev.attacker, curr.attacker, alpha),
        defender=_between(prev.defender, curr.defender, alpha),
    )
