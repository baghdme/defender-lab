"""Guard test: the simulation package must never import pygame.

`sim/` has to run headless, with no window, so reinforcement learning can step it
thousands of times a second on machines without a screen. pygame belongs only in `app/`.

The test reads each source file and parses it instead of importing it. That catches an
import anywhere in the file, including inside a function that has not run yet.
"""

import ast
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent / "sim"
FORBIDDEN = "pygame"


def _imported_modules(source: str) -> list[tuple[int, str]]:
    """Return (line number, module name) for every import in a Python source text.

    Args:
        source: The full text of a Python file.

    Returns:
        One entry per imported module. `import a, b` gives two entries;
        `from a.b import c` gives one entry for `a.b`.
    """
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module))
    return found


def _is_forbidden(module: str) -> bool:
    """Return True for `pygame` itself or any submodule such as `pygame.draw`."""
    return module == FORBIDDEN or module.startswith(FORBIDDEN + ".")


def test_sim_never_imports_pygame() -> None:
    """No file under `sim/` may import pygame or any of its submodules."""
    files = sorted(SIM_DIR.rglob("*.py"))
    assert files, f"no Python files found under {SIM_DIR}"

    offences = [
        f"{path.relative_to(SIM_DIR.parent).as_posix()}:{line} imports {module}"
        for path in files
        for line, module in _imported_modules(path.read_text(encoding="utf-8"))
        if _is_forbidden(module)
    ]

    assert not offences, "sim/ must not import pygame:\n" + "\n".join(offences)
