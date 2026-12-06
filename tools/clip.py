"""Render clips from recorded attacks: a GIF for the README and an MP4 video.

    python -m tools.clip --numbers 12,40,7 --gif docs/media/hero.gif --size 640x360
    python -m tools.clip --numbers 12,40,7,3,25 --mp4 docs/media/demo.mp4 --size 1280x720

The attacks come from clips/picks.json (written by tools.highlights): its seed, bot and
captions. They are played again with the same bot, which is deterministic, and drawn
with the game's own drawing code off-screen at double resolution, then a camera window
(about 28 x 16 m) that smoothly follows the ball and both players is cut out and scaled
to the clip's size: 30 frames per second, half speed for a second around each key
moment (the tackle, the shot, the post), a caption under each attack, and its result at
the end.

Needs the `clips` extra: pip install -e ".[clips]".
"""

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from app.game import RESULT_WORDS  # noqa: E402
from app.render import draw_frame  # noqa: E402
from app.sprites import Animator  # noqa: E402
from app.view import View  # noqa: E402
from sim.attack import attack_setup  # noqa: E402
from sim.config import Config  # noqa: E402
from sim.replay import Recording, replay_steps  # noqa: E402
from tools.highlights import CLIPS_DIR, record_attacks  # noqa: E402

CANVAS = (2560, 1440)
"""Frames are drawn at twice the game's size (about 34 pixels per metre)..."""
CAMERA = (960, 540)
"""...then a window of this many canvas pixels around the action is cut out."""
CAMERA_EASE = 0.15
"""Share of the way the camera moves toward the action each frame (smooth following)."""
SLOW_WINDOW = 30
"""Updates either side of a key moment shown at half speed (0.5 s of game time)."""
HOLD_FRAMES = 30
"""Frames the result stays on screen after each attack (1 s at 30 fps)."""
CAPTION_COLOUR = (240, 245, 240)


class Camera:
    """Follows the action smoothly: the ball, weighted with both players."""

    def __init__(self) -> None:
        self.centre: tuple[float, float] | None = None

    def window(self, view: View, state) -> pygame.Rect:
        """The canvas rectangle to cut out for this frame."""
        action = state.ball.pos * 0.5 + (state.attacker.pos + state.defender.pos) * 0.25
        x, y = view.world_to_screen(action)
        if self.centre is None:
            self.centre = (x, y)
        cx, cy = self.centre
        self.centre = (cx + (x - cx) * CAMERA_EASE, cy + (y - cy) * CAMERA_EASE)
        rect = pygame.Rect(0, 0, *CAMERA)
        rect.center = (round(self.centre[0]), round(self.centre[1]))
        return rect.clamp(pygame.Rect(0, 0, *CANVAS))


def _shot(canvas: pygame.Surface, window: pygame.Rect, size: tuple[int, int]) -> pygame.Surface:
    """The camera window cut out of the canvas and scaled to the clip's size."""
    return pygame.transform.smoothscale(canvas.subsurface(window), size)


def _banner(surface: pygame.Surface, font: pygame.font.Font, word: str) -> None:
    """The result in gold on a dark box near the top of the frame."""
    image = font.render(word, True, (255, 200, 40))
    box = image.get_rect(midtop=(surface.get_width() // 2, 18)).inflate(36, 12)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 170), backing.get_rect(), border_radius=12)
    surface.blit(backing, box)
    surface.blit(image, image.get_rect(center=box.center))


def _to_image(surface: pygame.Surface, size: tuple[int, int]):  # -> PIL.Image.Image
    """A pygame surface as a PIL image of the given size."""
    from PIL import Image

    image = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
    return image if image.size == size else image.resize(size, Image.LANCZOS)


def _caption(surface: pygame.Surface, font: pygame.font.Font, text: str) -> None:
    """A caption on a dark see-through strip at the bottom of the frame."""
    image = font.render(text, True, CAPTION_COLOUR)
    box = image.get_rect(midbottom=(surface.get_width() // 2, surface.get_height() - 16))
    box = box.inflate(28, 12)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 170), backing.get_rect(), border_radius=10)
    surface.blit(backing, box)
    surface.blit(image, image.get_rect(center=box.center))


def render_frames(
    recording: Recording,
    numbers: list[int],
    config: Config,
    size: tuple[int, int],
    captions: dict[int, str],
    keys: dict[int, int] | None = None,
) -> Iterator:  # Iterator[PIL.Image.Image]
    """Frames of the recorded attacks, in the given order.

    Args:
        recording: Recorded attacks (from `record_attacks` or a game session).
        numbers: Which attacks to show, in order.
        config: The rules.
        size: Frame size in pixels.
        captions: A caption per attack number.
        keys: The key moment's tick per attack, shown at half speed. None: no slow motion.
    """
    pygame.init()
    canvas = pygame.Surface(CANVAS)
    view = View.for_config(config, *CANVAS)
    scale = size[1] / 720
    font = pygame.font.SysFont("arial", max(12, round(30 * scale)), bold=True)
    small = pygame.font.SysFont("consolas", 18)
    banner_font = pygame.font.SysFont("arial", max(16, round(54 * scale)), bold=True)
    attacks = {a.number: a for a in recording.attacks}

    for number in numbers:
        attack = attacks[number]
        state, _ = attack_setup(recording.seed, number, config)
        animator = Animator()
        camera = Camera()
        key = (keys or {}).get(number)
        since_frame = 0
        for state_now, events in replay_steps(recording.seed, attack, config):
            animator.on_events(state, events)
            state = state_now
            since_frame += 1
            slow = key is not None and abs(state.tick - key) <= SLOW_WINDOW
            if not slow and since_frame < 2:
                continue
            animator.update(state, since_frame * config.dt)
            since_frame = 0
            draw_frame(canvas, view, config, state, small, None, animator=animator)
            frame = _shot(canvas, camera.window(view, state), size)
            _caption(frame, font, captions.get(number, ""))
            yield _to_image(frame, size)
        word = RESULT_WORDS.get(attack.outcome.reason, "") if attack.outcome else ""
        for _ in range(HOLD_FRAMES):
            draw_frame(canvas, view, config, state, small, None, animator=animator)
            frame = _shot(canvas, camera.window(view, state), size)
            _caption(frame, font, captions.get(number, ""))
            if word:
                _banner(frame, banner_font, word)
            yield _to_image(frame, size)


def write_gif(frames: list, path: Path, fps: int) -> None:
    """Write frames as a looping GIF, with a small shared palette to keep it light."""
    path.parent.mkdir(parents=True, exist_ok=True)
    palette = [f.convert("P", palette=1, colors=64) for f in frames]  # 1 = adaptive
    palette[0].save(
        path,
        save_all=True,
        append_images=palette[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )


def write_mp4(frames: list, path: Path, fps: int) -> None:
    """Write frames as an H.264 MP4 video."""
    import imageio.v2 as imageio
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=2) as w:
        for frame in frames:
            w.append_data(np.asarray(frame))


def contact_sheet(picks: dict, config: Config, path: Path) -> None:
    """One labelled frame per pick, at its key moment, on a grid of three columns."""
    pygame.init()
    numbers = [p["number"] for p in picks["picks"]]
    recording = record_attacks(picks["seed"], numbers, picks["bot"], config)
    tile, columns = (426, 240), 3
    rows = max(1, -(-len(numbers) // columns))
    sheet = pygame.Surface((tile[0] * columns, (tile[1] + 26) * rows))
    sheet.fill((20, 20, 20))
    font = pygame.font.SysFont("consolas", 16)
    canvas = pygame.Surface(CANVAS)
    view = View.for_config(config, *CANVAS)
    for i, pick in enumerate(picks["picks"]):
        attack = next(a for a in recording.attacks if a.number == pick["number"])
        animator = Animator()
        state, _ = attack_setup(recording.seed, attack.number, config)
        for state_now, events in replay_steps(recording.seed, attack, config):
            animator.on_events(state, events)
            animator.update(state_now, config.dt)
            state = state_now
            if state.tick >= pick["key"] + 6:
                break
        draw_frame(canvas, view, config, state, font, None, animator=animator)
        x, y = (i % columns) * tile[0], (i // columns) * (tile[1] + 26)
        sheet.blit(_shot(canvas, Camera().window(view, state), tile), (x, y + 26))
        label = f"{i + 1}. #{pick['number']}: {pick['caption']}"
        sheet.blit(font.render(label, True, CAPTION_COLOUR), (x + 6, y + 5))
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(sheet, str(path))


def main() -> None:
    """Render the chosen picks to a GIF and/or an MP4."""
    parser = argparse.ArgumentParser(description="Render clips from highlight picks.")
    parser.add_argument("--picks", type=Path, default=CLIPS_DIR / "picks.json")
    parser.add_argument("--numbers", required=True, help="attack numbers in order, e.g. 12,40,7")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--mp4", type=Path)
    parser.add_argument("--size", default="640x360")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-slow", action="store_true", help="no slow motion")
    args = parser.parse_args()

    picks = json.loads(args.picks.read_text(encoding="utf-8"))
    numbers = [int(n) for n in args.numbers.split(",")]
    by_number = {p["number"]: p for p in picks["picks"]}
    captions = {n: by_number[n]["caption"] if n in by_number else "" for n in numbers}
    keys = None if args.no_slow else {n: by_number[n]["key"] for n in numbers if n in by_number}
    width, height = (int(v) for v in args.size.split("x"))
    config = Config()
    recording = record_attacks(picks["seed"], numbers, picks["bot"], config)
    frames = list(render_frames(recording, numbers, config, (width, height), captions, keys))
    print(f"{len(frames)} frames, {len(frames) / args.fps:.1f} s")
    if args.gif:
        write_gif(frames, args.gif, args.fps)
        print(f"wrote {args.gif} ({args.gif.stat().st_size / 1e6:.1f} MB)")
    if args.mp4:
        write_mp4(frames, args.mp4, args.fps)
        print(f"wrote {args.mp4} ({args.mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
