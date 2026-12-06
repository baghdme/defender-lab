"""The rules: when an attack is over, who won it, and why.

Plain code over the events `step()` returns, so a person playing and the RL defender in
training are judged by exactly the same rules.
"""

from dataclasses import dataclass

from sim.events import BallWon, Events, Goal, Out, Timeout


@dataclass(frozen=True, slots=True)
class Outcome:
    """How an attack ended.

    Attributes:
        winner: "attacker" or "defender".
        reason: "goal", "ball won", "wide" (out over the goal line off the attacker),
            "out" or "time".
    """

    winner: str
    reason: str


def attack_outcome(events: Events) -> Outcome | None:
    """The outcome if these events end the attack, or None if play goes on.

    A goal wins over anything else in the same update. Ball won, out (off either player:
    in a 1v1 with no keeper, putting it out stops the attack) and the time limit are
    defender wins.
    """
    if any(isinstance(e, Goal) for e in events):
        return Outcome("attacker", "goal")
    for event in events:
        if isinstance(event, BallWon):
            return Outcome("defender", "ball won")
        if isinstance(event, Out):
            wide = event.line == "goal line" and event.last_touch == "attacker"
            return Outcome("defender", "wide" if wide else "out")
        if isinstance(event, Timeout):
            return Outcome("defender", "time")
    return None
