"""The view: converts positions on the pitch (metres) to pixels in the window.

Plain maths with no pygame, so it can be tested on its own. This is the only place
metres become pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.config import Config
from sim.vec2 import Vec2


@dataclass(frozen=True, slots=True)
class View:
    """How the playing area sits in the window.

    The scale is the largest that fits the whole area, plus room behind the goal line
    for the net, inside the window minus a margin. It is the same across and up the
    pitch, so nothing is stretched. The area is centred in the window.

    Attributes:
        width_px: Window width in pixels.
        height_px: Window height in pixels.
        pitch_width: Width of the playing area in metres.
        pitch_depth: Depth of the playing area in metres.
        margin_px: Empty border kept around the drawing, in pixels.
        below_goal_line_m: Extra metres shown behind the goal line, for the net.
    """

    width_px: int
    height_px: int
    pitch_width: float
    pitch_depth: float
    margin_px: int = 40
    below_goal_line_m: float = 2.5

    @classmethod
    def for_config(cls, config: Config, width_px: int, height_px: int) -> View:
        """Make a view of the playing area described by `config`."""
        return cls(width_px, height_px, config.pitch_width, config.pitch_depth)

    @property
    def scale(self) -> float:
        """Pixels per metre."""
        usable_w = self.width_px - 2 * self.margin_px
        usable_h = self.height_px - 2 * self.margin_px
        depth_shown = self.pitch_depth + self.below_goal_line_m
        return min(usable_w / self.pitch_width, usable_h / depth_shown)

    @property
    def _origin(self) -> tuple[float, float]:
        """Screen pixel of the pitch origin (0, 0), the centre of the goal line."""
        depth_shown_px = (self.pitch_depth + self.below_goal_line_m) * self.scale
        top_px = (self.height_px - depth_shown_px) / 2
        return self.width_px / 2, top_px + self.pitch_depth * self.scale

    def world_to_screen(self, pos: Vec2) -> tuple[float, float]:
        """Return the pixel for a pitch position.

        Screen y grows downward while pitch y grows up the pitch, so y is flipped.
        """
        ox, oy = self._origin
        return ox + pos.x * self.scale, oy - pos.y * self.scale

    def length_to_pixels(self, metres: float) -> float:
        """Return how many pixels a length in metres covers."""
        return metres * self.scale
