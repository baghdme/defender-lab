"""Real-time window for P1: shows the fixed timestep and interpolation working.

The ball rolls across the playing area and starts over when it leaves. Both players
stand still. A text line compares game time (steps / 60) with real time: they should
match at any frame rate.

Drawing here is deliberately rough (fixed scale, no pitch lines); proper drawing
arrives in T1.3.

Run:
    python -m app.play          normal speed
    python -m app.play --slow   adds 50 ms to every frame, imitating a weak computer
"""

import argparse
import time

import numpy as np
import pygame

from app.interpolate import interpolate
from app.timestep import advance
from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.vec2 import Vec2

WINDOW_SIZE = (1000, 560)
PIXELS_PER_METRE = 14
MARGIN = 24
FRAME_CAP = 240
"""Most frames drawn per second, so the window does not keep a CPU core busy."""
SLOW_FRAME_DELAY = 0.05
"""Extra seconds added to every frame with --slow."""

GRASS = (34, 120, 60)
WHITE = (240, 240, 240)
ATTACKER_COLOUR = (220, 60, 60)
DEFENDER_COLOUR = (60, 110, 220)
TEXT_COLOUR = (255, 255, 255)


def start_state(config: Config) -> State:
    """The demo's starting state: ball at the left touchline rolling right at 8 m/s."""
    half_width = config.pitch_width / 2
    return State(
        tick=0,
        ball=Body(pos=Vec2(-half_width, 17.5), vel=Vec2(8, 0), radius=config.ball_radius),
        attacker=Body(pos=Vec2(0, 25), vel=Vec2(0, 0), radius=config.player_radius),
        defender=Body(pos=Vec2(0, 10), vel=Vec2(0, 0), radius=config.player_radius),
    )


def ball_has_left(state: State, config: Config) -> bool:
    """True once the ball is past the right touchline (demo restart, not a game rule)."""
    return state.ball.pos.x > config.pitch_width / 2


def to_pixels(pos: Vec2, config: Config) -> tuple[int, int]:
    """Rough metres-to-pixels conversion for this demo; T1.3 replaces it.

    x = -half width lands at the left margin; y is flipped so up the pitch is up.
    """
    x = MARGIN + (pos.x + config.pitch_width / 2) * PIXELS_PER_METRE
    y = WINDOW_SIZE[1] - MARGIN - pos.y * PIXELS_PER_METRE
    return round(x), round(y)


def draw_body(
    screen: pygame.Surface, body: Body, colour: tuple[int, int, int], config: Config
) -> None:
    """Draw one body as a filled circle, at least 4 pixels across so the ball is visible."""
    radius_px = max(4, round(body.radius * PIXELS_PER_METRE))
    pygame.draw.circle(screen, colour, to_pixels(body.pos, config), radius_px)


def run(slow: bool) -> None:
    """Open the window and run the fixed-timestep loop until the window is closed."""
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Defender Lab: fixed timestep demo" + (" (slow)" if slow else ""))
    font = pygame.font.SysFont(None, 24)
    frame_limiter = pygame.time.Clock()

    config = Config()
    rng = np.random.default_rng(0)
    stand_still = Intents(attacker=Intent(), defender=Intent())

    prev = curr = start_state(config)
    accumulator = 0.0
    total_steps = 0
    started = last = time.perf_counter()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False

        now = time.perf_counter()
        frame = advance(accumulator, now - last, config.dt)
        last = now
        accumulator = frame.accumulator

        for _ in range(frame.steps):
            prev = curr
            curr, _events = step(curr, stand_still, rng, config)
            total_steps += 1
            if ball_has_left(curr, config):
                # Restart without sliding the ball back across the screen.
                prev = curr = start_state(config)

        drawn = interpolate(prev, curr, frame.alpha)
        screen.fill(GRASS)
        draw_body(screen, drawn.attacker, ATTACKER_COLOUR, config)
        draw_body(screen, drawn.defender, DEFENDER_COLOUR, config)
        draw_body(screen, drawn.ball, WHITE, config)

        game_time = total_steps * config.dt
        real_time = now - started
        info = (
            f"steps {total_steps}   game time {game_time:6.2f} s   real time {real_time:6.2f} s"
            f"   fps {frame_limiter.get_fps():5.1f}"
        )
        screen.blit(font.render(info, True, TEXT_COLOUR), (10, 8))
        pygame.display.flip()

        if slow:
            time.sleep(SLOW_FRAME_DELAY)
        frame_limiter.tick(FRAME_CAP)

    pygame.quit()


def main() -> None:
    """Parse the command line and run the demo."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--slow", action="store_true", help="add 50 ms to every frame to imitate a weak computer"
    )
    run(parser.parse_args().slow)


if __name__ == "__main__":
    main()
