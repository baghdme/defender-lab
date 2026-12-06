"""Watch a recorded session again: `python -m app.play --replay <file> [--attack N]`.

The recorded intents of both players are fed back into the simulation from the same
start, so the attack plays out exactly as it did. After each attack the final state hash
is compared with the recorded one: "hash OK" means a perfect replay, "MISMATCH" means
the code now plays this game differently. If the file was recorded with another code
version, a warning is shown first.

Keys: Space pause, F fast-forward (4x), N next attack, F3 debug overlay, Esc quit.
"""

import time
from pathlib import Path

import pygame

from app.game import RESULT_WORDS, code_version, draw_text_centre
from app.interpolate import interpolate
from app.play import (
    FRAME_CAP,
    LUNGE_TICKS,
    WINDOW_SIZE,
    draw_banner,
    draw_lunge,
    overlay_lines,
    plan_text,
)
from app.render import draw_frame
from app.timestep import advance
from app.view import View
from sim.attack import attack_setup
from sim.config import Config
from sim.events import Event, Tackle
from sim.replay import load_recording, replay_steps
from sim.rules import attack_outcome
from sim.state import state_hash

FAST = 4
"""How many times faster fast-forward plays."""
VERDICT_TICKS = 90
"""How long the result and the hash check stay on screen after an attack, in updates."""
WARNING_SECONDS = 4.0
"""How long the code-version warning stays on screen."""


def run_replay(path: Path, start_attack: int | None) -> None:
    """Open the window and play the recording at `path`, from attack `start_attack`."""
    recording = load_recording(path)
    attacks = [a for a in recording.attacks if start_attack is None or a.number >= start_attack]
    current_version = code_version()
    warning = None
    if recording.version != current_version:
        warning = f"recorded with {recording.version}, now {current_version}: may not match"
        print("Warning:", warning)

    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption(f"Defender Lab replay: {path.name}")
    font = pygame.font.SysFont("consolas", 18)
    board_font = pygame.font.SysFont("consolas", 24, bold=True)
    banner_font = pygame.font.SysFont("arial", 64, bold=True)
    frame_limiter = pygame.time.Clock()
    config = Config()
    view = View.for_config(config, *WINDOW_SIZE)

    index = 0
    paused = fast = show_overlay = False
    running = True
    started = last = time.perf_counter()
    accumulator = 0.0

    def load(i: int):
        attack = attacks[i]
        opening, plan = attack_setup(recording.seed, attack.number, config)
        return attack, plan, opening, replay_steps(recording.seed, attack, config)

    attack, plan, curr, steps = load(index) if attacks else (None, None, None, None)
    prev = curr
    history: list[Event] = []
    verdict_ticks, verdict = 0, ""
    lunge_until, lunge_toward, lunge_outcome, total = 0, None, "missed", 0

    while running and attack is not None:
        skip = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_f:
                    fast = not fast
                elif event.key == pygame.K_n:
                    skip = True
                elif event.key == pygame.K_F3:
                    show_overlay = not show_overlay

        now = time.perf_counter()
        frame = advance(accumulator, now - last, config.dt)
        last = now
        accumulator = frame.accumulator
        updates = 0 if paused else frame.steps * (FAST if fast else 1)

        for _ in range(updates):
            if verdict_ticks > 0:
                verdict_ticks -= 1
                if verdict_ticks == 0:
                    skip = True
                    break  # this attack is over; the next one loads after the loop
                continue
            prev = curr
            nxt = next(steps, None)
            if nxt is None:
                outcome = attack_outcome(history)
                ok = state_hash(curr) == attack.final_hash
                word = RESULT_WORDS.get(outcome.reason, "") if outcome else ""
                verdict = f"{word}   {'hash OK' if ok else 'MISMATCH'}"
                print(f"attack {attack.number}: {verdict}")
                verdict_ticks = VERDICT_TICKS
                continue
            curr, events = nxt
            total += 1
            history.extend(events)
            for e in events:
                if isinstance(e, Tackle):
                    lunge_until, lunge_outcome = total + LUNGE_TICKS, e.outcome
                    lunge_toward = prev.ball.pos - prev.defender.pos

        if skip:
            index += 1
            if index >= len(attacks):
                break
            attack, plan, curr, steps = load(index)
            prev, history, verdict_ticks = curr, [], 0

        shown = curr if paused or verdict_ticks else interpolate(prev, curr, frame.alpha)
        lines = None
        if show_overlay:
            lines = overlay_lines(
                curr, frame, frame_limiter.get_fps(), total, now - started, config, None, None
            )
        draw_frame(screen, view, config, shown, font, lines)
        if total < lunge_until and lunge_toward is not None:
            draw_lunge(screen, view, shown, lunge_toward, lunge_outcome, config)
        mode = "PAUSED" if paused else "4x" if fast else "1x"
        draw_text_centre(screen, board_font, f"REPLAY  {plan_text(attack.number, plan)}  {mode}", 6)
        if warning and now - started < WARNING_SECONDS:
            draw_text_centre(screen, font, warning, 40)
        if verdict_ticks:
            draw_banner(screen, view, banner_font, verdict)
        pygame.display.flip()
        frame_limiter.tick(FRAME_CAP)

    pygame.quit()
