"""Recording and replaying games: both players' intents, every update.

The simulation is deterministic, so a game is fully described by its session seed, the
attack number and what both players wished at every update. A recording stores exactly
that, plus each attack's result and the state hash at its end. Replaying feeds the
recorded intents back into `step()` from the same start, and must reach the same hash:
a different hash means the code now plays the game differently.

Both players are recorded, so replays depend only on the physics, not on the attacker's
script. Runs of identical updates are stored once with a count. The attacker re-aims a
little almost every update, so runs are short and a session of 20 attacks is a few
hundred kilobytes (about 500 KB measured); the numbers are stored exactly, because
rounding them would break the replay. The format is plain JSON.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from sim.attack import AttackResult, attack_setup, step_rng
from sim.config import Config
from sim.events import Event, Events
from sim.rules import Outcome, attack_outcome
from sim.state import Intent, Intents, Shoot, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

FORMAT = 1
"""Version of the file layout, so old files can be recognised if it ever changes."""

EncodedIntent = dict
"""An intent as plain JSON values: "m" move [x, y], "t" tackle, "s" shot [x, y, power]."""
Step = tuple[int, EncodedIntent, EncodedIntent]
"""A run of identical updates: how many, the attacker's intent, the defender's intent."""


def encode_intent(intent: Intent) -> EncodedIntent:
    """An intent as plain JSON values; only the parts that are set are written."""
    encoded: EncodedIntent = {}
    if intent.move.length() > 0:
        encoded["m"] = [intent.move.x, intent.move.y]
    if intent.tackle:
        encoded["t"] = True
    if intent.shoot is not None:
        shot = intent.shoot
        encoded["s"] = [shot.target.x, shot.target.y, shot.power]
    return encoded


def decode_intent(encoded: EncodedIntent) -> Intent:
    """The intent written by `encode_intent`."""
    move = Vec2(*encoded["m"]) if "m" in encoded else Vec2(0.0, 0.0)
    shoot = None
    if "s" in encoded:
        x, y, power = encoded["s"]
        shoot = Shoot(target=Vec2(x, y), power=power)
    return Intent(move=move, tackle=bool(encoded.get("t", False)), shoot=shoot)


@dataclass
class AttackRecord:
    """One recorded attack.

    Attributes:
        number: The attack's number in the session (it sets the start and the dice).
        steps: Runs of identical updates, in order.
        outcome: How it ended, once it has.
        final_hash: The state hash at the end, once it has ended.
    """

    number: int
    steps: list[Step] = field(default_factory=list)
    outcome: Outcome | None = None
    final_hash: str = ""


@dataclass
class Recording:
    """A recorded session.

    Attributes:
        seed: The session seed.
        version: The code version it was recorded with (the git commit).
        attacks: The attacks, in order.
    """

    seed: int
    version: str
    attacks: list[AttackRecord] = field(default_factory=list)

    def start_attack(self, number: int) -> None:
        """Begin recording attack `number`."""
        self.attacks.append(AttackRecord(number=number))

    def add_step(self, intents: Intents) -> None:
        """Record one update's intents, merging it into the last run if identical."""
        steps = self.attacks[-1].steps
        attacker, defender = encode_intent(intents.attacker), encode_intent(intents.defender)
        if steps and steps[-1][1] == attacker and steps[-1][2] == defender:
            count, _, _ = steps[-1]
            steps[-1] = (count + 1, attacker, defender)
        else:
            steps.append((1, attacker, defender))

    def end_attack(self, outcome: Outcome, final_hash: str) -> None:
        """Close the current attack with its result and final state hash."""
        self.attacks[-1].outcome = outcome
        self.attacks[-1].final_hash = final_hash


def save_recording(recording: Recording, path: Path) -> None:
    """Write a recording as JSON. Only finished attacks are written."""
    finished = [a for a in recording.attacks if a.outcome is not None]
    data = {
        "format": FORMAT,
        "version": recording.version,
        "seed": recording.seed,
        "attacks": [
            {
                "number": a.number,
                "steps": [list(step) for step in a.steps],
                "winner": a.outcome.winner,
                "reason": a.outcome.reason,
                "hash": a.final_hash,
            }
            for a in finished
            if a.outcome is not None
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def load_recording(path: Path) -> Recording:
    """Read a recording written by `save_recording`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    attacks = [
        AttackRecord(
            number=a["number"],
            steps=[(count, attacker, defender) for count, attacker, defender in a["steps"]],
            outcome=Outcome(winner=a["winner"], reason=a["reason"]),
            final_hash=a["hash"],
        )
        for a in data["attacks"]
    ]
    return Recording(seed=data["seed"], version=data["version"], attacks=attacks)


def replay_steps(seed: int, attack: AttackRecord, config: Config) -> Iterator[tuple[State, Events]]:
    """Play a recorded attack again, yielding the state and events after every update.

    It starts from the opening state; that state itself is not yielded.
    """
    state, _ = attack_setup(seed, attack.number, config)
    rng = step_rng(seed, attack.number)
    for count, attacker, defender in attack.steps:
        intents = Intents(attacker=decode_intent(attacker), defender=decode_intent(defender))
        for _ in range(count):
            state, events = step(state, intents, rng, config)
            yield state, events


def replay_attack(seed: int, attack: AttackRecord, config: Config) -> AttackResult:
    """Replay a recorded attack to its end and report how it went."""
    state, _ = attack_setup(seed, attack.number, config)
    history: list[Event] = []
    for state, events in replay_steps(seed, attack, config):
        history.extend(events)
    outcome = attack_outcome(history) or Outcome(winner="nobody", reason="unfinished")
    return AttackResult(outcome=outcome, steps=state.tick, final_hash=state_hash(state))
