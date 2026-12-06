"""The score of a play session: a fixed number of attacks, defended and conceded.

No pygame here, so it can be tested without a window.
"""

from collections import Counter

from sim.rules import Outcome


class SessionScore:
    """Counts the outcomes of a session of attacks.

    Attributes:
        attacks: How many attacks a session has (20).
        defended: Attacks the defender won so far.
        conceded: Attacks the attacker won so far (goals).
        by_reason: How many attacks ended each way ("goal", "ball won", "wide", "out",
            "time").
    """

    def __init__(self, attacks: int = 20) -> None:
        self.attacks = attacks
        self.reset()

    def reset(self) -> None:
        """Start the session over: attack 1, nothing counted."""
        self.defended = 0
        self.conceded = 0
        self.by_reason: Counter[str] = Counter()

    @property
    def played(self) -> int:
        """Attacks finished so far."""
        return self.defended + self.conceded

    @property
    def attack_number(self) -> int:
        """The number of the attack being played now, from 1."""
        return self.played + 1

    @property
    def finished(self) -> bool:
        """True once every attack of the session has been played."""
        return self.played >= self.attacks

    def record(self, outcome: Outcome) -> None:
        """Count one finished attack."""
        if outcome.winner == "defender":
            self.defended += 1
        else:
            self.conceded += 1
        self.by_reason[outcome.reason] += 1

    def scoreboard(self) -> str:
        """The line shown at the top of the screen during play."""
        number = min(self.attack_number, self.attacks)
        return (
            f"Attack {number} / {self.attacks}   "
            f"Defended {self.defended}   Conceded {self.conceded}"
        )

    def summary(self) -> list[str]:
        """The lines of the end-of-session summary."""
        how = ", ".join(
            f"{reason} {count}"
            for reason, count in sorted(self.by_reason.items(), key=lambda pair: -pair[1])
        )
        return [
            f"Defended {self.defended} of {self.attacks}",
            f"Conceded {self.conceded}",
            f"How: {how}",
            "Enter: play another session   Esc: quit",
        ]
