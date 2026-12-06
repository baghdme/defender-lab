"""Find highlight moments for clips: play many attacks with a bot defending and label them.

    python -m tools.highlights --attacks 2000 --seed 0 --bot blends

Each attack is labelled from its events and the ball's path: "slide wins it", "poked
loose", "<move>, goal", "off the post", "own goal". The best few of each kind are
written to clips/picks.json (seed, bot, attack numbers, captions and the key moment of
each) and shown on a contact sheet, clips/contact_sheet.png, one frame per candidate at
its key moment. tools.clip renders the chosen ones. clips/ is git-ignored.
"""

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sim.attack import attack_setup, play_attack
from sim.bots import BOTS
from sim.config import Config
from sim.events import BallWon, Events, Goal, Shot, Tackle
from sim.replay import Recording, replay_steps
from sim.state import State

CLIPS_DIR = Path("clips")
POST_NEAR = 0.35
"""The ball within this distance of a post's centre, just before or after it reverses
direction, counts as off the post (a fast ball moves about 0.3 m per update)."""


@dataclass(frozen=True, slots=True)
class Highlight:
    """A labelled attack.

    Attributes:
        number: The attack's number in the session.
        labels: What happened, most notable first.
        key_tick: The update of the key moment (the tackle, the shot, the post).
        steps: How many updates the attack lasted.
    """

    number: int
    labels: tuple[str, ...]
    key_tick: int
    steps: int


def labels_for(move: str, timeline: list[tuple[State, Events]]) -> tuple[list[str], int]:
    """What happened in an attack, and the tick of its key moment.

    Args:
        move: The attacker's move ("straight", "cut inside", ...).
        timeline: The state and events after every update, in order.

    Returns:
        Labels, most notable first, and the key tick (0 if there are no labels).
    """
    found: list[tuple[int, str, int]] = []  # (rank, label, tick); lower rank first
    last_shot = None
    won_tackle = None
    previous: State | None = None
    for state, events in timeline:
        for event in events:
            if isinstance(event, Shot):
                last_shot = event.tick
            elif isinstance(event, Tackle) and event.outcome == "won":
                won_tackle = event.tick
            elif isinstance(event, Tackle) and event.outcome == "loose":
                found.append((3, "poked loose", event.tick))
            elif isinstance(event, BallWon) and won_tackle is not None:
                found.append((1, "slide wins it", won_tackle))
            elif isinstance(event, Goal):
                if event.last_touch == "defender":
                    found.append((2, "own goal", event.tick))
                else:
                    found.append((2, f"{move}, goal", last_shot or event.tick))
        if previous is not None:
            for post_x in (-3.66, 3.66):
                near = any(
                    (s.ball.pos.x - post_x) ** 2 + s.ball.pos.y**2 <= POST_NEAR**2
                    for s in (previous, state)
                )
                reversed_ = previous.ball.vel.dot(state.ball.vel) < 0
                if near and reversed_:
                    found.append((0, "off the post", state.tick))
        previous = state
    found.sort(key=lambda item: item[0])
    labels = list(dict.fromkeys(label for _, label, _ in found))
    return labels, (found[0][2] if found else 0)


def record_attacks(seed: int, numbers: Iterable[int], bot: str, config: Config) -> Recording:
    """Play and record the given attacks of a session with a bot defending."""
    recording = Recording(seed=seed, version="highlights")
    for number in numbers:
        recording.start_attack(number)
        result = play_attack(seed, number, BOTS[bot], config, on_step=recording.add_step)
        recording.end_attack(result.outcome, result.final_hash)
    return recording


def find_highlights(seed: int, attacks: int, bot: str, config: Config) -> list[Highlight]:
    """Play attacks 1 to `attacks` and return every one that has a label."""
    recording = record_attacks(seed, range(1, attacks + 1), bot, config)
    found = []
    for attack in recording.attacks:
        _, plan = attack_setup(seed, attack.number, config)
        timeline = list(replay_steps(seed, attack, config))
        labels, key = labels_for(plan.move, timeline)
        if labels:
            found.append(Highlight(attack.number, tuple(labels), key, len(timeline)))
    return found


def best(highlights: list[Highlight], per_label: int) -> list[Highlight]:
    """The best few per main label: attacks of 3 to 8 s first, then the shortest."""

    def quality(h: Highlight) -> tuple[bool, int]:
        return (not 180 <= h.steps <= 480, h.steps)

    chosen: dict[str, list[Highlight]] = {}
    for h in sorted(highlights, key=quality):
        group = chosen.setdefault(h.labels[0], [])
        if len(group) < per_label:
            group.append(h)
    return [h for group in chosen.values() for h in group]


def main() -> None:
    """Find highlights, write clips/picks.json and a contact sheet."""
    parser = argparse.ArgumentParser(description="Find highlight moments for clips.")
    parser.add_argument("--attacks", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bot", choices=sorted(BOTS), default="blends")
    parser.add_argument("--per-label", type=int, default=3)
    args = parser.parse_args()

    config = Config()
    picks = best(find_highlights(args.seed, args.attacks, args.bot, config), args.per_label)
    CLIPS_DIR.mkdir(exist_ok=True)
    data = {
        "seed": args.seed,
        "bot": args.bot,
        "picks": [
            {"number": h.number, "caption": h.labels[0], "labels": h.labels, "key": h.key_tick}
            for h in picks
        ],
    }
    (CLIPS_DIR / "picks.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    for i, h in enumerate(picks, 1):
        print(f"{i:2}. attack {h.number:5}  {h.steps / 60:4.1f} s  {', '.join(h.labels)}")

    from tools.clip import contact_sheet  # imported here: it needs pygame and pillow

    contact_sheet(data, config, CLIPS_DIR / "contact_sheet.png")
    print(f"wrote {CLIPS_DIR / 'picks.json'} and {CLIPS_DIR / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
