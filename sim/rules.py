"""The rules: when an attack is over, who won it, and why.

Plain code over the events `step()` returns during an attack, so a person playing and
the RL defender in training are judged by exactly the same rules.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from sim.events import BallWon, Event, Goal, Out, Shot, Timeout

MISSED_WINDOW = 120
"""Updates after an uncontested shot (2 s at 60 updates a second) within which the ball
going out off the attacker is a missed chance, wherever it goes out."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """How an attack ended.

    Attributes:
        winner: "attacker", "defender" or "nobody".
        reason: "goal", "own goal" (in off the defender: still conceded), "ball won",
            "wide" (out over the goal line off the attacker),
            "missed" (the same after a shot the defender did not contest), "out" or
            "time".
    """

    winner: str
    reason: str


def attack_outcome(events: Sequence[Event]) -> Outcome | None:
    """The outcome if the attack's events so far end it, or None if play goes on.

    `events` are all the events of the attack in order (one update's events also work).
    A goal wins over anything else. Ball won, out (off either player: in a 1v1 with no
    keeper, putting it out stops the attack) and the time limit are defender wins.

    A missed chance, which nobody wins: the ball goes out off the attacker within
    `MISSED_WINDOW` of a shot the defender did not contest, over any line (off a post
    and out over a touchline too). The defender was beaten and the attacker missed. A
    defender touch in between makes the last touch theirs, so it is the defender's.
    Otherwise, out over the goal line off the attacker is "wide".
    """
    for event in events:
        if isinstance(event, Goal):
            own = event.last_touch == "defender"
            return Outcome("attacker", "own goal" if own else "goal")
    last_shot: Shot | None = None
    for event in events:
        if isinstance(event, Shot):
            last_shot = event
        elif isinstance(event, BallWon):
            return Outcome("defender", "ball won")
        elif isinstance(event, Out):
            if event.last_touch == "attacker":
                soon = last_shot is not None and event.tick - last_shot.tick <= MISSED_WINDOW
                if soon and last_shot is not None and not last_shot.contested:
                    return Outcome("nobody", "missed")
                if event.line == "goal line":
                    return Outcome("defender", "wide")
            return Outcome("defender", "out")
        elif isinstance(event, Timeout):
            return Outcome("defender", "time")
    return None
