"""Fixed rules of the world: everything that stays the same for a whole episode."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Config:
    """Fixed settings read by `step()`.

    Nothing during play changes these. A different episode may use a different
    `Config`, but one episode always uses the same one.

    Attributes:
        pitch_width: Width of the playing area across the pitch, in metres.
        pitch_depth: Depth from the goal line up the pitch, in metres.
        goal_width: Distance between the posts, in metres.
        dt: Game time covered by one call to `step()`, in seconds.
        player_max_speed: Top running speed of a player, in metres per second.
        player_radius: Radius of a player's collision circle, in metres.
        ball_radius: Radius of the ball, in metres.
    """

    pitch_width: float = 68.0
    pitch_depth: float = 35.0
    goal_width: float = 7.32
    dt: float = 1 / 60
    player_max_speed: float = 8.0
    player_radius: float = 0.4
    ball_radius: float = 0.11
