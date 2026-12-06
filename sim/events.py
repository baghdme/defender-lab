"""Events: things that happen during one update, returned by `step()`.

Events are returned, never printed or acted on inside the simulation. The game, RL
training, tests and replays each decide for themselves what an event means to them.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Goal:
    """The ball went into the goal.

    Attributes:
        tick: The tick of the state `step()` returned, the update the goal happened in.
        last_touch: Who touched the ball last before it went in: "attacker",
            "defender" (an own goal) or None.
    """

    tick: int
    last_touch: str | None = None


@dataclass(frozen=True, slots=True)
class Tackle:
    """The defender tried a tackle.

    Attributes:
        tick: The tick of the state `step()` returned.
        outcome: "won" (the ball is poked to the defender), "loose" (poked away from
            both players) or "missed".
        win_chance: The chance it had of winning the ball, from 0 to 1.
        loose_chance: The chance it had of poking the ball loose, from 0 to 1.
    """

    tick: int
    outcome: str
    win_chance: float
    loose_chance: float


@dataclass(frozen=True, slots=True)
class Shot:
    """The attacker shot.

    Attributes:
        tick: The tick of the state `step()` returned.
        contested: Whether the defender contested it: within the pressure range of the
            shooter, or that close to the line from the ball to the middle of the goal
            and between them. A wide shot only counts for the defender if it was.
    """

    tick: int
    contested: bool = False


@dataclass(frozen=True, slots=True)
class Out:
    """The ball crossed a line of the area (not between the posts, which is a goal).

    Attributes:
        tick: The tick of the state `step()` returned.
        line: "touchline", "far edge" or "goal line" (outside the posts).
        last_touch: Who touched the ball last: "attacker", "defender" or None.
        from_shot: True if nobody had played the ball since a shot (posts aside).
    """

    tick: int
    line: str
    last_touch: str | None
    from_shot: bool = False


@dataclass(frozen=True, slots=True)
class BallWon:
    """The defender gained possession.

    Attributes:
        tick: The tick of the state `step()` returned.
    """

    tick: int


@dataclass(frozen=True, slots=True)
class Timeout:
    """The attack reached the time limit.

    Attributes:
        tick: The tick of the state `step()` returned.
    """

    tick: int


Event = Goal | Tackle | Shot | Out | BallWon | Timeout
"""Any event. Later phases add more types here."""

Events = tuple[Event, ...]
"""Everything that happened during one update, in the order it happened."""
