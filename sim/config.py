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
        player_acceleration: Most speed a player gains per second, in metres per second
            squared.
        player_braking: Most speed a player loses per second when slowing down, stopping
            or turning back, in metres per second squared. Stronger than acceleration,
            because real players brake harder than they speed up.
        player_radius: Radius of a player's collision circle, in metres.
        ball_radius: Radius of the ball, in metres.
        post_radius: Radius of each goal post, in metres. The posts stand on the goal line
            at x = ±goal_width / 2.
        ball_friction: Speed the grass takes off a rolling ball every second, at any
            speed, in metres per second squared.
        ball_drag: Air drag on the ball, per metre. The air takes `ball_drag × speed²`
            off the ball's speed every second, so it matters most for fast balls.
    """

    pitch_width: float = 68.0
    pitch_depth: float = 35.0
    goal_width: float = 7.32
    dt: float = 1 / 60
    player_max_speed: float = 8.0
    player_acceleration: float = 7.0
    player_braking: float = 12.0
    player_radius: float = 0.4
    ball_radius: float = 0.11
    post_radius: float = 0.06
    ball_friction: float = 1.0
    ball_drag: float = 0.015
