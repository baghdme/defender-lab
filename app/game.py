"""The playable game: a session of 20 attacks against the scripted attacker.

Each attack: 1 s ready (nothing moves), play until the rules end it, then 1.5 s showing
the result (GOAL, BALL WON, WIDE, OUT or TIME). After 20 attacks a summary shows how many
were defended and how; Enter starts another session.

Keys: arrows or WASD to move, Shift to jockey at half speed, Space to tackle, P to pause,
R to restart the session, F3 for the debug overlay, Esc to quit.

Every attack is seeded from the session seed and its number, so with the same seed and
the same keys a session plays out the same way. Shots, tackles, goals, possession
changes and results are written to logs/play.txt, and every session is recorded to
replays/ (both players' intents, every update) so any attack can be watched again with
`python -m app.play --replay <file>`.
"""

import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame

from app.controls import PressLatch
from app.interpolate import interpolate
from app.play import (
    FRAME_CAP,
    LUNGE_TICKS,
    SLOW_FRAME_DELAY,
    WINDOW_SIZE,
    draw_banner,
    draw_lunge,
    keyboard_move,
    overlay_lines,
    plan_text,
)
from app.playlog import PlayLog, describe
from app.render import draw_frame
from app.session import SessionScore
from app.timestep import advance
from app.view import View
from sim.attack import attack_setup, step_rng
from sim.attacker import AttackerMemory, AttackPlan, attacker_intent
from sim.config import Config
from sim.events import Goal, Shot, Tackle
from sim.replay import Recording, save_recording
from sim.rules import Outcome, attack_outcome
from sim.state import Intent, Intents, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

READY_TICKS = 60
"""How long the opening positions are shown before an attack starts, in updates (1 s)."""
RESULT_TICKS = 90
"""How long the result is shown after an attack ends, in updates (1.5 s)."""
RESULT_WORDS = {
    "goal": "GOAL",
    "own goal": "OWN GOAL",
    "ball won": "BALL WON",
    "wide": "WIDE",
    "out": "OUT",
    "time": "TIME",
    "missed": "MISSED",
}
TEXT_COLOUR = (240, 245, 240)
REPLAY_DIR = Path("replays")


def code_version() -> str:
    """The current git commit, stored in recordings; "unknown" outside a git checkout."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def new_recording(seed: int, version: str) -> tuple[Recording, Path]:
    """An empty recording for a new session, and the file it is saved to."""
    return Recording(
        seed=seed, version=version
    ), REPLAY_DIR / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.json"


def draw_text_centre(screen: pygame.Surface, font: pygame.font.Font, text: str, y: int) -> None:
    """One line of text centred across the window at height `y`."""
    image = font.render(text, True, TEXT_COLOUR)
    screen.blit(image, image.get_rect(midtop=(screen.get_width() // 2, y)))


def draw_summary(screen: pygame.Surface, font: pygame.font.Font, lines: list[str]) -> None:
    """The end-of-session summary on a dark see-through box in the middle."""
    box = pygame.Rect(0, 0, 560, 40 + 34 * len(lines))
    box.center = (screen.get_width() // 2, screen.get_height() // 2)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 190), backing.get_rect(), border_radius=14)
    screen.blit(backing, box)
    for i, line in enumerate(lines):
        draw_text_centre(screen, font, line, box.top + 20 + 34 * i)


def run_game(seed: int, slow: bool) -> None:
    """Open the window and play sessions of 20 attacks until the window is closed."""
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Defender Lab")
    pygame.key.set_repeat()
    font = pygame.font.SysFont("consolas", 18)
    board_font = pygame.font.SysFont("consolas", 24, bold=True)
    banner_font = pygame.font.SysFont("arial", 64, bold=True)
    frame_limiter = pygame.time.Clock()

    config = Config()
    view = View.for_config(config, *WINDOW_SIZE)
    score = SessionScore(attacks=20)
    log = PlayLog()
    tackle_button = PressLatch()
    version = code_version()
    recording, replay_path = new_recording(seed, version)

    def begin_attack() -> tuple[State, AttackPlan, np.random.Generator]:
        state, plan = attack_setup(seed, score.attack_number, config)
        log.write([f"--- {plan_text(score.attack_number, plan)}"])
        recording.start_attack(score.attack_number)
        attack_events.clear()
        return state, plan, step_rng(seed, score.attack_number)

    attack_events: list = []
    curr, plan, rng = begin_attack()
    prev = curr
    memory = AttackerMemory()
    phase, phase_ticks = "ready", READY_TICKS
    outcome: Outcome | None = None
    paused = show_overlay = False
    lunge_until, lunge_toward, lunge_outcome = 0, Vec2(0, 0), "missed"
    last_goal = last_tackle = None
    last_shot = "none"
    total_steps = 0
    accumulator = 0.0
    started = last = time.perf_counter()

    running = True
    while running:
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F3:
                    show_overlay = not show_overlay
                elif event.key == pygame.K_p and phase != "summary":
                    paused = not paused
                elif event.key == pygame.K_r:
                    restart = True
                elif event.key == pygame.K_RETURN and phase == "summary":
                    restart = True
                elif event.key == pygame.K_SPACE:
                    tackle_button.press()
        if restart:
            score.reset()
            log.write(["=== new session"])
            recording, replay_path = new_recording(seed, version)
            curr, plan, rng = begin_attack()
            prev, memory = curr, AttackerMemory()
            phase, phase_ticks, paused = "ready", READY_TICKS, False
        held_move = keyboard_move(pygame.key.get_pressed())

        now = time.perf_counter()
        frame = advance(accumulator, now - last, config.dt)
        last = now
        accumulator = frame.accumulator

        for _ in range(0 if paused else frame.steps):
            prev = curr
            if phase != "play":
                tackle_button.take()  # presses only count during play
            if phase in ("ready", "result"):
                phase_ticks -= 1
                if phase_ticks > 0:
                    continue
                if phase == "ready":
                    phase = "play"
                    continue
                if score.finished:
                    phase = "summary"
                    log.write(["=== " + " | ".join(score.summary()[:3])])
                    continue
                curr, plan, rng = begin_attack()
                prev, memory = curr, AttackerMemory()
                phase, phase_ticks = "ready", READY_TICKS
                continue
            if phase != "play":
                continue

            attacker, memory = attacker_intent(plan, memory, curr, config)
            player = Intent(move=held_move, tackle=tackle_button.take())
            intents = Intents(attacker=attacker, defender=player)
            recording.add_step(intents)
            curr, events = step(curr, intents, rng, config)
            total_steps += 1
            log.write(describe(prev, curr, events, config))
            for event in events:
                if isinstance(event, Goal):
                    last_goal = event
                elif isinstance(event, Shot):
                    out, speed = prev.attacker.pos.length(), curr.ball.vel.length()
                    last_shot = f"{out:.1f} m out, {speed:.1f} m/s"
                elif isinstance(event, Tackle):
                    last_tackle = event
                    lunge_until = total_steps + LUNGE_TICKS
                    lunge_toward = prev.ball.pos - prev.defender.pos
                    lunge_outcome = event.outcome
            attack_events.extend(events)
            outcome = attack_outcome(attack_events)
            if outcome is not None:
                score.record(outcome)
                recording.end_attack(outcome, state_hash(curr))
                save_recording(recording, replay_path)
                log.write([f"RESULT {RESULT_WORDS[outcome.reason]} ({outcome.winner} wins)"])
                attack_events.clear()
                phase, phase_ticks = "result", RESULT_TICKS

        shown = curr if phase != "play" else interpolate(prev, curr, frame.alpha)
        lines = None
        if show_overlay:
            fps = frame_limiter.get_fps()
            lines = overlay_lines(
                curr, frame, fps, total_steps, now - started, config, last_goal, last_tackle
            )
            lines.append(plan_text(score.attack_number, plan))
            lines.append(f"last shot {last_shot}")
        draw_frame(screen, view, config, shown, font, lines)
        if total_steps < lunge_until:
            draw_lunge(screen, view, shown, lunge_toward, lunge_outcome, config)
        draw_text_centre(screen, board_font, score.scoreboard(), 6)
        if phase == "summary":
            draw_summary(screen, board_font, score.summary())
        elif paused:
            draw_banner(screen, view, banner_font, "PAUSED")
        elif phase == "result" and outcome is not None:
            draw_banner(screen, view, banner_font, RESULT_WORDS[outcome.reason])
        elif phase == "ready":
            draw_banner(screen, view, banner_font, "READY")
        pygame.display.flip()

        if slow:
            time.sleep(SLOW_FRAME_DELAY)
        frame_limiter.tick(FRAME_CAP)

    log.close()
    pygame.quit()
