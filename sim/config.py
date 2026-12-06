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
        bounce_player_player: Bounciness when two players collide. 0 means no bounce at
            all, 1 means a perfect bounce. Players lean on each other, so 0.
        bounce_player_post: Bounciness when a player runs into a post.
        bounce_ball_player: Bounciness of the ball off a player.
        bounce_ball_post: Bounciness of the ball off a post.
        reach: Distance from a player's centre to the ball's centre within which the
            ball is at their feet, in metres.
        touch_speed_factor: A dribble touch sends the ball this many times faster than
            the player is running.
        touch_direction_error: Typical (standard deviation) direction error of a dribble
            touch, in degrees.
        touch_strength_error: Typical (standard deviation) strength error of a dribble
            touch, as a share of the planned speed.
        touch_max_change: The most a dribble touch can change the ball's velocity away
            from the player's own velocity, in metres per second. A touch is a push of
            limited strength: at a sprint it turns the ball over several touches.
        heavy_touch_chance: When a touch asks for more change than `touch_max_change`
            (a sharp turn at speed), the chance that it comes out heavy: the full change
            at once, which usually loses the ball.
        keep_range: A player keeps possession while the ball stays within this distance
            of their centre, in metres.
        control_speed_limit: A loose ball moving faster than this relative to a player,
            in metres per second, cannot be controlled by them; it just bounces off.
        tackle_reach: Ball further than this from the defender's centre, in metres:
            the tackle always misses.
        tackle_sure_distance: Ball this close or closer, in metres: distance does not
            lower the tackle chance.
        tackle_best_chance: Tackle chance from the front at the sure distance.
        tackle_front: Chance factor when the defender is within 45° of the attacker's
            running direction.
        tackle_side: Chance factor between 45° and 135°.
        tackle_behind: Chance factor beyond 135° (tackling from behind).
        poke_speed: Speed of the ball after a won tackle, toward the defender and
            relative to them, in metres per second.
        recovery_time: How long the defender is off balance after a missed tackle, in
            seconds.
        recovery_speed_factor: Share of max speed while recovering.
        loose_share: Of the chance a tackle does not win, the share that still pokes
            the ball loose, before scaling by the distance factor.
        loose_speed: Speed of a ball poked loose, in metres per second.
        loose_spread: A ball poked loose goes sideways to the line between the players,
            turned by up to this many degrees either way.
        scramble_time: After a ball is poked loose, nobody can trap it for this long, in
            seconds.
        attack_time_limit: How long an attack may last before the defender wins it on
            time, in seconds. 20 s for playing; training uses its own config.
        run_off: How far past each line of the area players may go before they are
            stopped, in metres. The ball is out as soon as it crosses a line.
        shot_speed_min: Ball speed of a shot at power 0, in metres per second.
        shot_speed_max: Ball speed of a shot at power 1, in metres per second.
        shot_error_base: Typical direction error of any shot, in degrees.
        shot_error_power: Extra typical error at full power, in degrees (in proportion
            to power).
        shot_error_pressure: Extra typical error with the defender right on the shooter,
            in degrees, fading linearly to 0 at `pressure_range`.
        pressure_range: Distance between the players' centres within which the defender
            puts the shooter under pressure, in metres.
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
    bounce_player_player: float = 0.0
    bounce_player_post: float = 0.0
    bounce_ball_player: float = 0.5
    bounce_ball_post: float = 0.7
    reach: float = 0.7
    touch_speed_factor: float = 1.15
    touch_direction_error: float = 3.0
    touch_strength_error: float = 0.08
    touch_max_change: float = 4.0
    heavy_touch_chance: float = 0.05
    keep_range: float = 2.5
    control_speed_limit: float = 12.0
    tackle_reach: float = 1.2
    tackle_sure_distance: float = 0.5
    tackle_best_chance: float = 0.85
    tackle_front: float = 1.0
    tackle_side: float = 0.6
    tackle_behind: float = 0.3
    poke_speed: float = 6.0
    recovery_time: float = 0.6
    recovery_speed_factor: float = 0.3
    loose_share: float = 0.5
    loose_speed: float = 5.0
    loose_spread: float = 15.0
    scramble_time: float = 0.3
    attack_time_limit: float = 20.0
    run_off: float = 2.0
    shot_speed_min: float = 15.0
    shot_speed_max: float = 30.0
    shot_error_base: float = 4.0
    shot_error_power: float = 3.0
    shot_error_pressure: float = 5.0
    pressure_range: float = 2.0
