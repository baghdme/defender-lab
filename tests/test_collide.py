"""Tests for collision detection (P2, task T2.2).

Detection only finds who overlaps whom, how deep, and in which direction. Nothing is
pushed apart or bounced here; that is collision response (T2.3).
"""

import pytest

from sim.collide import Contact, circle_contact, edge_contacts, find_contacts, post_positions
from sim.config import Config
from sim.state import Body, State
from sim.vec2 import Vec2

CONFIG = Config(run_off=0.0)
"""The P2 edge rules: players stopped exactly at the lines. The 2 m run-off strip
(added in P4) is tested in test_rules.py."""
R = CONFIG.player_radius
BALL_R = CONFIG.ball_radius


def body(x: float, y: float, radius: float = R) -> Body:
    """A still body at (x, y)."""
    return Body(pos=Vec2(x, y), vel=Vec2(0, 0), radius=radius)


def make_state(ball: Body, attacker: Body, defender: Body) -> State:
    """A state with the given bodies."""
    return State(tick=0, ball=ball, attacker=attacker, defender=defender)


def far_apart() -> State:
    """Everyone well away from each other, the posts and the edges."""
    return make_state(body(10, 20, BALL_R), body(-10, 25), body(0, 10))


# --- One pair of circles -----------------------------------------------------------------


def test_circles_apart_do_not_touch() -> None:
    """Centres 2 m apart with radii 0.4 + 0.4: no contact."""
    assert circle_contact("a", Vec2(0, 0), R, "b", Vec2(2, 0), R) is None


def test_circles_exactly_touching_do_not_count() -> None:
    """Distance equal to the radii added together is touching, not overlapping."""
    assert circle_contact("a", Vec2(0, 0), R, "b", Vec2(2 * R, 0), R) is None


def test_overlapping_circles_give_depth_and_direction() -> None:
    """Two players 0.7 m apart overlap by 0.8 − 0.7 = 0.1 m; direction points a → b."""
    contact = circle_contact("a", Vec2(0, 10), R, "b", Vec2(0.7, 10), R)
    assert contact is not None
    assert (contact.a, contact.b) == ("a", "b")
    assert contact.depth == pytest.approx(0.1)
    assert contact.normal == Vec2(1, 0)


def test_direction_has_length_one_at_an_angle() -> None:
    """Centres (0, 0) and (0.3, 0.4) are 0.5 m apart: depth 0.3, direction (0.6, 0.8)."""
    contact = circle_contact("a", Vec2(0, 0), R, "b", Vec2(0.3, 0.4), R)
    assert contact is not None
    assert contact.depth == pytest.approx(0.3)
    assert contact.normal.x == pytest.approx(0.6)
    assert contact.normal.y == pytest.approx(0.8)
    assert contact.normal.length() == pytest.approx(1)


def test_same_centre_uses_a_fixed_direction() -> None:
    """With no direction between them, the contact points straight up the pitch."""
    contact = circle_contact("a", Vec2(5, 5), R, "b", Vec2(5, 5), R)
    assert contact is not None
    assert contact.normal == Vec2(0, 1)
    assert contact.depth == pytest.approx(2 * R)


# --- The posts and the edges -------------------------------------------------------------


def test_posts_stand_on_the_goal_line_at_half_the_goal_width() -> None:
    """Left post at (−3.66, 0), right post at (+3.66, 0)."""
    left, right = post_positions(CONFIG)
    assert left == Vec2(-CONFIG.goal_width / 2, 0)
    assert right == Vec2(CONFIG.goal_width / 2, 0)


def test_player_inside_the_area_touches_no_edge() -> None:
    """A player whose body just reaches the right edge is still inside."""
    assert edge_contacts("defender", body(34 - R, 10), CONFIG) == ()


def test_player_past_the_side_gives_one_edge_contact() -> None:
    """Centre at x = 33.8: the body pokes 0.2 m past the right edge; direction back in."""
    (contact,) = edge_contacts("defender", body(33.8, 10), CONFIG)
    assert (contact.a, contact.b) == ("right edge", "defender")
    assert contact.depth == pytest.approx(0.2)
    assert contact.normal == Vec2(-1, 0)


def test_player_in_a_corner_gives_two_edge_contacts() -> None:
    """Past the left edge and the far edge at once: two contacts, both pointing back in."""
    contacts = edge_contacts("attacker", body(-33.9, 34.8), CONFIG)
    by_edge = {c.a: c for c in contacts}
    assert set(by_edge) == {"left edge", "far edge"}
    assert by_edge["left edge"].normal == Vec2(1, 0)
    assert by_edge["left edge"].depth == pytest.approx(0.3)
    assert by_edge["far edge"].normal == Vec2(0, -1)
    assert by_edge["far edge"].depth == pytest.approx(0.2)


def test_player_past_the_goal_line_gives_a_contact() -> None:
    """Centre at y = 0.1: the body pokes 0.3 m behind the goal line."""
    (contact,) = edge_contacts("defender", body(10, 0.1), CONFIG)
    assert contact.a == "goal line"
    assert contact.depth == pytest.approx(0.3)
    assert contact.normal == Vec2(0, 1)


# --- The whole state ---------------------------------------------------------------------


def test_no_contacts_when_everyone_is_apart() -> None:
    """Nothing overlaps, so the result is an empty tuple."""
    assert find_contacts(far_apart(), CONFIG) == ()


def test_players_overlapping_each_other() -> None:
    """Attacker and defender 0.7 m apart give one attacker–defender contact."""
    state = make_state(body(10, 20, BALL_R), body(0, 10.7), body(0, 10))
    (contact,) = find_contacts(state, CONFIG)
    assert (contact.a, contact.b) == ("attacker", "defender")
    assert contact.depth == pytest.approx(0.1)


def test_ball_against_a_player_and_a_post() -> None:
    """The ball overlaps the defender; another state has it overlapping the right post."""
    against_player = make_state(body(0, 10.45, BALL_R), body(-10, 25), body(0, 10))
    (contact,) = find_contacts(against_player, CONFIG)
    assert (contact.a, contact.b) == ("ball", "defender")
    assert contact.depth == pytest.approx(0.06)

    half = CONFIG.goal_width / 2
    against_post = make_state(body(half, 0.1, BALL_R), body(-10, 25), body(0, 10))
    (contact,) = find_contacts(against_post, CONFIG)
    assert (contact.a, contact.b) == ("ball", "right post")
    assert contact.depth == pytest.approx(BALL_R + CONFIG.post_radius - 0.1)


def test_player_against_a_post() -> None:
    """A defender standing on the left post gives a defender–left post contact."""
    half = CONFIG.goal_width / 2
    state = make_state(body(10, 20, BALL_R), body(-10, 25), body(-half, R))
    (contact,) = find_contacts(state, CONFIG)
    assert (contact.a, contact.b) == ("defender", "left post")
    assert contact.depth == pytest.approx(CONFIG.post_radius)


def test_ball_past_an_edge_gives_no_contact() -> None:
    """The ball may leave the area, so it never touches an edge."""
    state = make_state(body(40, 20, BALL_R), body(-10, 25), body(0, 10))
    assert find_contacts(state, CONFIG) == ()


def test_all_contacts_are_gathered_in_a_fixed_order() -> None:
    """Several contacts at once come back together, always in the same order."""
    half = CONFIG.goal_width / 2
    state = make_state(
        ball=body(0, 10.45, BALL_R),  # touching the defender
        attacker=body(0, 10.7),  # touching the defender
        defender=body(0, 10),
    )
    pairs = [(c.a, c.b) for c in find_contacts(state, CONFIG)]
    assert pairs == [("attacker", "defender"), ("ball", "attacker"), ("ball", "defender")]

    crowded = make_state(body(half, 0.1, BALL_R), body(33.8, 20), body(-half, R))
    first = find_contacts(crowded, CONFIG)
    assert isinstance(first, tuple)
    assert first == find_contacts(crowded, CONFIG)
    assert [(c.a, c.b) for c in first] == [
        ("defender", "left post"),
        ("ball", "right post"),
        ("right edge", "attacker"),
    ]


def test_contact_is_frozen() -> None:
    """A contact cannot be changed after it is made."""
    contact = Contact(a="a", b="b", normal=Vec2(1, 0), depth=0.1)
    with pytest.raises(AttributeError):
        contact.depth = 0.2  # type: ignore[misc]
