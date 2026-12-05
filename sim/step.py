"""`step()`: the only function that moves the world forward."""

import dataclasses

import numpy as np

from sim.config import Config
from sim.state import Body, Intent, Intents, State

Events = tuple[object, ...]
"""What happened during one update. Always empty in P1; the event type arrives in P2."""


def _drive_player(body: Body, intent: Intent, config: Config) -> Body:
    """Set a player's velocity from its intent, then move it for one update.

    The intent is capped at length 1, so no controller can make a player faster than
    max speed (for example by holding two directions at once). In P1 the velocity
    changes instantly; acceleration arrives in P2.
    """
    vel = intent.move.clamped(1.0) * config.player_max_speed
    return dataclasses.replace(body, vel=vel).moved(config.dt)


def step(
    state: State, intents: Intents, rng: np.random.Generator, config: Config
) -> tuple[State, Events]:
    """Advance the world by one update of `config.dt` seconds.

    Reads nothing but its inputs, so the same inputs always give the same result. The
    given state is never changed; a new one is returned.

    Args:
        state: The world now.
        intents: What each player wants this update.
        rng: The episode's seeded random generator. Unused in P1.
        config: The fixed rules, including `dt`.

    Returns:
        The world one update later, and the events that happened during it.
    """
    new_state = dataclasses.replace(
        state,
        tick=state.tick + 1,
        ball=state.ball.moved(config.dt),
        attacker=_drive_player(state.attacker, intents.attacker, config),
        defender=_drive_player(state.defender, intents.defender, config),
    )
    return new_state, ()
