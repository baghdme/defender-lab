"""The game state, the players' intents, and a fingerprint of the state.

Everything here is frozen: to change a value, build a new object with
`dataclasses.replace`. Collections inside these types are tuples, never lists.
"""

import dataclasses
import hashlib
from dataclasses import dataclass

from sim.vec2 import Vec2


@dataclass(frozen=True, slots=True)
class Body:
    """Anything that moves: the ball or a player.

    Attributes:
        pos: Position of the centre, in metres.
        vel: Velocity, in metres per second.
        radius: Radius of the collision circle, in metres.
    """

    pos: Vec2
    vel: Vec2
    radius: float

    def moved(self, dt: float) -> "Body":
        """Return a copy moved along its velocity for `dt` seconds."""
        return dataclasses.replace(self, pos=self.pos + self.vel * dt)


@dataclass(frozen=True, slots=True)
class State:
    """Everything that changes during play, at one moment.

    Attributes:
        tick: Number of `step()` calls since the episode started. The simulation's
            only clock: game time in seconds is `tick * config.dt`.
        ball: The ball.
        attacker: The attacking player.
        defender: The defending player.
        possession: Whose ball it is: "attacker", "defender", or None when it is loose.
        recovery: Updates left before the defender recovers from a missed tackle; 0 when
            they are not recovering.
        scramble: Updates left during which nobody can trap a ball that was just poked
            loose; 0 otherwise.
        last_touch: Who touched the ball last: "attacker", "defender" or None. A touch,
            a shot, a tackle that reaches it, gaining control, and any bounce off a
            player count.
        shot_in_flight: True from a shot until the ball is next played: touched,
            controlled, tackled, or bounced off a player. A bounce off a post does not
            end it.
    """

    tick: int
    ball: Body
    attacker: Body
    defender: Body
    possession: str | None = None
    recovery: int = 0
    scramble: int = 0
    last_touch: str | None = None
    shot_in_flight: bool = False


@dataclass(frozen=True, slots=True)
class Shoot:
    """A wish to shoot.

    Attributes:
        target: The point aimed at, in metres (for example a corner of the goal).
        power: How hard, from 0 to 1. Harder is faster and less accurate.
    """

    target: Vec2
    power: float


@dataclass(frozen=True, slots=True)
class Intent:
    """What one player wants to do for one update.

    Every controller (keyboard, scripted attacker, RL agent, replay) produces this
    same type, so `step()` never knows who is playing.

    Attributes:
        move: Wanted direction and share of max speed. Length 0 means stand still,
            length 1 means full speed. Longer vectors are capped at 1 by `step()`.
            For the player in possession it says where to take the ball.
        tackle: True to tackle on this update. Only the defender's is read.
        shoot: A shot to take on this update, or None. Only the attacker's is read.
    """

    move: Vec2 = Vec2(0.0, 0.0)
    tackle: bool = False
    shoot: Shoot | None = None


@dataclass(frozen=True, slots=True)
class Intents:
    """One intent per player for one update."""

    attacker: Intent
    defender: Intent


def _flatten(value: object) -> str:
    """Turn a state value into exact text.

    Floats use `float.hex`, which writes every bit of the number, so two floats give
    the same text only if they are exactly equal.
    """
    if value is None:
        return "None"
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, int):
        return str(value)
    if dataclasses.is_dataclass(value):
        fields = dataclasses.fields(value)
        inner = ",".join(f"{f.name}={_flatten(getattr(value, f.name))}" for f in fields)
        return f"{type(value).__name__}({inner})"
    if isinstance(value, tuple):
        return "(" + ",".join(_flatten(item) for item in value) + ")"
    raise TypeError(f"cannot hash a value of type {type(value).__name__}")


def state_hash(state: State) -> str:
    """Return a short hex fingerprint of every value in the state.

    Two states have the same hash only if every field is exactly equal. Used to check
    that runs and replays match.
    """
    return hashlib.sha256(_flatten(state).encode()).hexdigest()[:16]
