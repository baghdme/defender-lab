"""Defender bots: simple hand-written defenders, used as benchmarks.

Each bot looks at the state and returns an `Intent`, like every other controller. They
are reference points for judging the RL defender later, not its teachers or opponents:

- stands: does nothing. The floor: how often the attacker scores with no defending.
- jockeys: stays goal-side of the ball at half speed and never tackles. What positioning
  alone is worth.
- presses: runs at the ball and tackles when it is close. What aggression is worth.
- blends: jockeys goal-side until the ball is within 3 m, then presses. Closer to how a
  person defends; used for filming clips, and a first step to the P6 baseline.
"""

from collections.abc import Callable

from sim.config import Config
from sim.state import Intent, State
from sim.vec2 import Vec2

DefenderBot = Callable[[State, Config], Intent]
"""A defender controller: the state in, a wish out."""

GOAL_CENTRE = Vec2(0.0, 0.0)
JOCKEY_GAP = 2.0
"""How far from the ball, toward the middle of the goal, the jockeying bot stands."""
JOCKEY_SHARE = 0.5
"""Share of top speed the jockeying bot moves at."""
PRESS_TACKLE_DISTANCE = 0.6
"""The pressing bot tackles when the ball is this close to its centre, in metres."""
BLEND_PRESS_RANGE = 3.0
"""The blending bot switches from jockeying to pressing within this distance of the ball."""
BLEND_JOCKEY_SHARE = 0.8
"""Share of top speed the blending bot jockeys at, quicker than the jockeying bot."""


def stands(state: State, config: Config) -> Intent:
    """Do nothing."""
    return Intent()


def jockeys(state: State, config: Config) -> Intent:
    """Head for the spot 2 m from the ball toward the middle of the goal, at half speed."""
    spot = state.ball.pos + (GOAL_CENTRE - state.ball.pos).normalized() * JOCKEY_GAP
    return Intent(move=(spot - state.defender.pos).normalized() * JOCKEY_SHARE)


def presses(state: State, config: Config) -> Intent:
    """Run at the ball at full speed; tackle when the attacker has it within 0.6 m."""
    to_ball = state.ball.pos - state.defender.pos
    close = to_ball.length() <= PRESS_TACKLE_DISTANCE
    return Intent(move=to_ball.normalized(), tackle=state.possession == "attacker" and close)


def blends(state: State, config: Config) -> Intent:
    """Jockey goal-side (at 80% speed) until the ball is within 3 m, then press."""
    if (state.ball.pos - state.defender.pos).length() <= BLEND_PRESS_RANGE:
        return presses(state, config)
    spot = state.ball.pos + (GOAL_CENTRE - state.ball.pos).normalized() * JOCKEY_GAP
    return Intent(move=(spot - state.defender.pos).normalized() * BLEND_JOCKEY_SHARE)


BOTS: dict[str, DefenderBot] = {
    "stands": stands,
    "jockeys": jockeys,
    "presses": presses,
    "blends": blends,
}
"""The bots by name, as the runner picks them."""
