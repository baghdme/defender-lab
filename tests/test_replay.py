"""Tests for recording and replaying games (P5, task T5.2).

A recording holds the session seed and, for every attack, both players' intents for
every update (runs of identical updates stored once), the result and the state hash at
the end. Replaying feeds the recorded intents back into step() from the same start and
must reach exactly the same hash.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np

from sim.attack import play_attack
from sim.bots import presses
from sim.config import Config
from sim.replay import (
    Recording,
    decode_intent,
    encode_intent,
    load_recording,
    replay_attack,
    save_recording,
)
from sim.state import Intent, Intents, Shoot
from sim.vec2 import Vec2

CONFIG = Config()


def jittery_presser(seed: int):
    """The pressing bot, plus random extra tackle presses (seeded), like a nervous player."""
    extra = np.random.default_rng(seed)

    def bot(state, config):
        intent = presses(state, config)
        return dataclasses.replace(intent, tackle=intent.tackle or extra.random() < 0.05)

    return bot


def record_session(seed: int, attacks: int) -> Recording:
    """Play and record a session with the jittery pressing bot defending."""
    recording = Recording(seed=seed, version="test")
    for number in range(1, attacks + 1):
        recording.start_attack(number)
        result = play_attack(
            seed, number, jittery_presser(number), CONFIG, on_step=recording.add_step
        )
        recording.end_attack(result.outcome, result.final_hash)
    return recording


def test_intents_survive_encoding() -> None:
    """Move, tackle and shot come back exactly, through JSON text and back."""
    for intent in [
        Intent(),
        Intent(move=Vec2(0.123456789, -0.987654321)),
        Intent(move=Vec2(1, 0), tackle=True),
        Intent(move=Vec2(0, -1), shoot=Shoot(target=Vec2(2.8, 0), power=1.0)),
    ]:
        assert decode_intent(json.loads(json.dumps(encode_intent(intent)))) == intent


def test_repeated_updates_are_stored_once() -> None:
    """300 identical updates take one entry, with a count of 300."""
    recording = Recording(seed=0, version="test")
    recording.start_attack(1)
    same = Intents(attacker=Intent(move=Vec2(0, -1)), defender=Intent(move=Vec2(1, 0)))
    for _ in range(300):
        recording.add_step(same)
    assert len(recording.attacks[0].steps) == 1
    assert recording.attacks[0].steps[0][0] == 300


def test_a_recorded_session_replays_with_every_hash_matching(tmp_path: Path) -> None:
    """The tracker's metric: record 20 attacks, save, load, replay: every hash matches."""
    recording = record_session(seed=3, attacks=20)
    path = tmp_path / "session.json"
    save_recording(recording, path)
    loaded = load_recording(path)
    assert loaded.seed == 3 and len(loaded.attacks) == 20
    for attack in loaded.attacks:
        replayed = replay_attack(loaded.seed, attack, CONFIG)
        assert replayed.final_hash == attack.final_hash, f"attack {attack.number}"
        assert replayed.outcome == attack.outcome


def test_a_session_file_stays_small(tmp_path: Path) -> None:
    """20 attacks in well under 1 MB."""
    path = tmp_path / "session.json"
    save_recording(record_session(seed=4, attacks=20), path)
    assert path.stat().st_size < 1_000_000


def test_a_changed_input_gives_a_mismatch() -> None:
    """Flip one recorded tackle in an attack: the replay no longer reaches the hash."""
    recording = record_session(seed=5, attacks=6)
    changed = 0
    for attack in recording.attacks:
        steps = attack.steps
        for i, (count, attacker, defender) in enumerate(steps):
            if not defender.get("t"):
                flipped = dict(defender, t=True)
                steps[i] = (count, attacker, flipped)
                break
        if replay_attack(recording.seed, attack, CONFIG).final_hash != attack.final_hash:
            changed += 1
    assert changed > 0
