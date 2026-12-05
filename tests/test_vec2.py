"""Tests for `Vec2`, the 2D vector used for every position and velocity."""

import dataclasses
import math

import pytest

from sim.vec2 import Vec2


def test_add_and_subtract() -> None:
    """Vectors add and subtract component by component."""
    assert Vec2(1, 2) + Vec2(3, 4) == Vec2(4, 6)
    assert Vec2(5, 5) - Vec2(2, 3) == Vec2(3, 2)


def test_scale_from_either_side() -> None:
    """A vector times a number scales both components, written either way round."""
    assert Vec2(1, -2) * 3 == Vec2(3, -6)
    assert 3 * Vec2(1, -2) == Vec2(3, -6)


def test_dot() -> None:
    """The dot product multiplies matching components and adds them."""
    assert Vec2(1, 2).dot(Vec2(3, 4)) == 11


def test_length() -> None:
    """Length is Pythagoras: (3, 4) has length 5."""
    assert Vec2(3, 4).length() == 5


def test_normalized_keeps_direction_with_length_one() -> None:
    """Normalising (3, 4) gives (0.6, 0.8): same direction, length 1."""
    n = Vec2(3, 4).normalized()
    assert n.x == pytest.approx(0.6)
    assert n.y == pytest.approx(0.8)
    assert n.length() == pytest.approx(1)


def test_normalized_zero_vector_is_zero() -> None:
    """(0, 0) has no direction; normalising it returns (0, 0) instead of crashing."""
    assert Vec2(0, 0).normalized() == Vec2(0, 0)


def test_clamped_shrinks_long_vectors_to_the_limit() -> None:
    """A diagonal (1, 1) has length 1.41; clamped to 1 it becomes about (0.707, 0.707)."""
    c = Vec2(1, 1).clamped(1)
    assert c.x == pytest.approx(1 / math.sqrt(2))
    assert c.y == pytest.approx(1 / math.sqrt(2))
    assert c.length() == pytest.approx(1)


def test_clamped_leaves_short_vectors_alone() -> None:
    """A vector already within the limit is returned unchanged."""
    assert Vec2(0.3, 0.4).clamped(1) == Vec2(0.3, 0.4)
    assert Vec2(0, 0).clamped(1) == Vec2(0, 0)


def test_is_frozen() -> None:
    """A Vec2 cannot be changed after it is made."""
    v = Vec2(1, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.x = 5  # type: ignore[misc]
