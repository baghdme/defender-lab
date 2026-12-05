"""Keyboard controls: held keys become a wish to move, and a press becomes one tackle.

No pygame here: the window reads the keys and passes plain booleans in, so this can be
tested without a window. The result is the same `Intent` every controller produces.
"""

from sim.vec2 import Vec2

JOCKEY_SHARE = 0.5
"""Share of top speed while Shift is held (jockeying)."""


def move_from_keys(up: bool, down: bool, left: bool, right: bool, jockey: bool) -> Vec2:
    """The wish to move from the held arrow keys.

    Up is up the pitch (toward the far edge). Opposite keys cancel. A diagonal is
    shortened to length 1 first, then halved when jockeying, so Shift always means half
    of top speed, straight or diagonal.

    Args:
        up: Up arrow or W held.
        down: Down arrow or S held.
        left: Left arrow or A held.
        right: Right arrow or D held.
        jockey: Shift held.
    """
    direction = Vec2(float(right) - float(left), float(up) - float(down)).normalized()
    return direction * (JOCKEY_SHARE if jockey else 1.0)


class PressLatch:
    """Remembers a button press until one simulation step takes it.

    A press belongs to a frame, and a frame can run 0, 1 or several steps. `take()`
    returns True to exactly one step: the first one after the press. Presses made
    before that step is taken count as one.
    """

    def __init__(self) -> None:
        self._pressed = False

    def press(self) -> None:
        """Record a press (call once per key-down, never while the key is held)."""
        self._pressed = True

    def take(self) -> bool:
        """True if a press is waiting; the press is then used up."""
        pressed, self._pressed = self._pressed, False
        return pressed
