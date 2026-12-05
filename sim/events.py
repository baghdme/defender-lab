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
    """

    tick: int


@dataclass(frozen=True, slots=True)
class Tackle:
    """The defender tried a tackle.

    Attributes:
        tick: The tick of the state `step()` returned.
        success: True if it won the ball (poked it loose), False if it missed.
    """

    tick: int
    success: bool


Event = Goal | Tackle
"""Any event. Later phases add more types here."""

Events = tuple[Event, ...]
"""Everything that happened during one update, in the order it happened."""
