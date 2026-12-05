"""A small 2D vector type for positions (metres) and velocities (metres per second)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vec2:
    """An immutable 2D vector.

    Every operation returns a new vector; a `Vec2` can never be changed after it is
    made. Operators mirror the maths: `pos + vel * dt`.

    Attributes:
        x: Component across the pitch.
        y: Component up the pitch.
    """

    x: float
    y: float

    def __add__(self, other: Vec2) -> Vec2:
        """Return the component-wise sum `self + other`."""
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        """Return the component-wise difference `self - other`."""
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> Vec2:
        """Return the vector scaled by the number `k` (`v * k`)."""
        return Vec2(self.x * k, self.y * k)

    def __rmul__(self, k: float) -> Vec2:
        """Return the vector scaled by the number `k` (`k * v`)."""
        return self * k

    def dot(self, other: Vec2) -> float:
        """Return the dot product: how much of one vector points along the other."""
        return self.x * other.x + self.y * other.y

    def length(self) -> float:
        """Return the length of the vector (Pythagoras). For a velocity, this is speed."""
        return math.hypot(self.x, self.y)

    def normalized(self) -> Vec2:
        """Return a vector with the same direction and length 1.

        The zero vector has no direction, so it is returned as the zero vector instead
        of raising a division by zero.
        """
        length = self.length()
        if length == 0:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / length, self.y / length)

    def rotated(self, angle: float) -> Vec2:
        """Return the vector turned counter-clockwise by `angle` radians, same length."""
        cos, sin = math.cos(angle), math.sin(angle)
        return Vec2(self.x * cos - self.y * sin, self.x * sin + self.y * cos)

    def clamped(self, max_length: float) -> Vec2:
        """Return the vector shrunk to `max_length` if it is longer, unchanged otherwise.

        Args:
            max_length: The longest the result may be. Must not be negative.
        """
        length = self.length()
        if length <= max_length:
            return self
        return self * (max_length / length)
