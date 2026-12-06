"""A plain-text log of a play session: shots, tackles, goals and changes of possession.

Written only when playing with --keys, to `logs/play.txt` (git-ignored), so a moment that
looked odd can be read back afterwards. Full recording and exact replay come in P5.
"""

from pathlib import Path

from sim.config import Config
from sim.events import Events, Goal, Out, Shot, Tackle
from sim.state import State

LOG_PATH = Path("logs") / "play.txt"
DEFLECTION_CHANGE = 4.0
"""A change of the ball's velocity bigger than this in one update, in metres per second,
next to a player who does not have the ball, is logged as a deflection off them."""
DEFLECTION_NEAR = 1.0
"""How close that player's centre must be to the ball, in metres."""


def _when(state: State, config: Config) -> str:
    """The time of an update since the attack started, as text."""
    return f"t={state.tick * config.dt:.2f} s"


def describe(before: State, after: State, events: Events, config: Config) -> list[str]:
    """One readable line per thing that happened in the update from `before` to `after`.

    Shots give the shooter's distance from the middle of the goal and the ball's speed
    just after; tackles give their outcome and chances; a change of possession says who
    had the ball before and after, and how far it was from the player who lost it. A
    sudden change of the ball's velocity next to a player who does not have it, with no
    shot or tackle, is a deflection off that player (a body bump).
    """
    when = _when(after, config)
    lines = []
    for event in events:
        if isinstance(event, Shot):
            out = before.attacker.pos.length()
            speed = after.ball.vel.length()
            kind = "contested" if event.contested else "uncontested"
            lines.append(f"{when}  SHOT from {out:.1f} m out, ball {speed:.1f} m/s, {kind}")
        elif isinstance(event, Tackle):
            chances = f"{event.win_chance:.0%} win, {event.loose_chance:.0%} loose"
            lines.append(f"{when}  TACKLE {event.outcome} ({chances})")
        elif isinstance(event, Goal):
            own = " (own goal: last touch defender)" if event.last_touch == "defender" else ""
            lines.append(f"{when}  GOAL{own}")
        elif isinstance(event, Out):
            flight = " (the shot, not played since)" if event.from_shot else ""
            lines.append(
                f"{when}  OUT over the {event.line}, last touch {event.last_touch}{flight}"
            )
    kicked = any(isinstance(e, (Shot, Tackle)) for e in events)
    trapped = before.possession is None and after.possession is not None
    change = (after.ball.vel - before.ball.vel).length()
    if not kicked and not trapped and change > DEFLECTION_CHANGE:
        for name in ("attacker", "defender"):
            player = getattr(after, name)
            near = (after.ball.pos - player.pos).length() <= DEFLECTION_NEAR
            if name != before.possession and near:
                speeds = f"{before.ball.vel.length():.1f} -> {after.ball.vel.length():.1f} m/s"
                lines.append(f"{when}  ball deflected off the {name}, {speeds}")
    if after.possession != before.possession:
        old = before.possession or "loose"
        new = after.possession or "loose"
        line = f"{when}  ball: {old} -> {new}"
        if before.possession is not None:
            loser = getattr(after, before.possession)
            gap = (after.ball.pos - loser.pos).length()
            line += f", {gap:.1f} m from the {before.possession}"
        lines.append(line)
    return lines


class PlayLog:
    """Appends lines to the session's log file, starting a fresh file each session."""

    def __init__(self, path: Path = LOG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8")

    def write(self, lines: list[str]) -> None:
        """Write the lines and flush, so the file is readable while still playing."""
        for line in lines:
            self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        self._file.close()
