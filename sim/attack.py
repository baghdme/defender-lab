"""One attack from start to finish, without a window.

The game window and the headless runner set attacks up with the same code here, so
attack n of a session with seed s starts identically in both. The same seed, number
and defender always give the same attack.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sim.attacker import AttackerMemory, AttackPlan, attacker_intent, plan_attack, start_attack
from sim.bots import DefenderBot
from sim.config import Config
from sim.events import Event
from sim.rules import Outcome, attack_outcome
from sim.state import Intents, State, state_hash
from sim.step import step


@dataclass(frozen=True, slots=True)
class AttackResult:
    """How one attack went.

    Attributes:
        outcome: Who won it and why.
        steps: How many updates it lasted.
        final_hash: The state hash at the end, a fingerprint of exactly how it played.
    """

    outcome: Outcome
    steps: int
    final_hash: str


def attack_setup(seed: int, number: int, config: Config) -> tuple[State, AttackPlan]:
    """Opening positions and the attacker's plan for attack `number` of a session.

    The attack's own generator is seeded with the session seed and the attack number.
    """
    attack_rng = np.random.default_rng([seed, number])
    return start_attack(attack_rng, config), plan_attack(attack_rng)


def step_rng(seed: int, number: int) -> np.random.Generator:
    """The generator `step()` reads during attack `number` (touches, tackles, shots)."""
    return np.random.default_rng([seed, number, 1])


def play_attack(
    seed: int,
    number: int,
    defender: DefenderBot,
    config: Config,
    on_step: Callable[[Intents], None] | None = None,
) -> AttackResult:
    """Play attack `number` of the session with `seed`, with a bot defending.

    It always ends: the time limit is one of the rules. `on_step`, if given, is called
    with each update's intents before the update, for example to record the attack.
    """
    state, plan = attack_setup(seed, number, config)
    rng = step_rng(seed, number)
    memory = AttackerMemory()
    history: list[Event] = []
    while True:
        attacker, memory = attacker_intent(plan, memory, state, config)
        intents = Intents(attacker=attacker, defender=defender(state, config))
        if on_step is not None:
            on_step(intents)
        state, events = step(state, intents, rng, config)
        history.extend(events)
        outcome = attack_outcome(history)
        if outcome is not None:
            return AttackResult(outcome=outcome, steps=state.tick, final_hash=state_hash(state))
