"""Tests for the progress picture and README roadmap generator (tools/progress.py)."""

import xml.etree.ElementTree as ET

import pytest

from tools.progress import (
    DONE,
    PHASES,
    README_PATH,
    ROADMAP_END,
    ROADMAP_START,
    render_svg,
    roadmap_markdown,
    update_readme,
)


def test_svg_is_valid_xml_with_the_svg_root() -> None:
    """The picture parses as XML and its root element is <svg>."""
    root = ET.fromstring(render_svg())
    assert root.tag == "{http://www.w3.org/2000/svg}svg"


def test_done_ids_are_real_task_ids() -> None:
    """Every ID marked done exists in the plan, so a typo cannot go unnoticed."""
    task_ids = {task.id for phase in PHASES for task in phase.tasks}
    assert DONE <= task_ids


def test_roadmap_has_one_row_per_phase() -> None:
    """The table has a header, a divider, and one row for each phase."""
    lines = roadmap_markdown().splitlines()
    assert len(lines) == 2 + len(PHASES)


def test_phase_status_follows_its_tasks() -> None:
    """A phase is done when all its tasks are, in progress when some are."""
    table = roadmap_markdown(frozenset({"T0.1", "T0.2", "T1.1"}))
    assert "| P0 | Setup | ✅ Done |" in table
    assert "| P1 | Engine core | 🟡 In progress |" in table
    assert "| P2 | Physics | ⬜ Not started |" in table


def test_update_readme_replaces_only_the_roadmap() -> None:
    """Text outside the markers is kept; the old table between them is replaced."""
    text = f"intro\n{ROADMAP_START}\nold table\n{ROADMAP_END}\noutro\n"
    updated = update_readme(text)
    assert updated.startswith("intro\n")
    assert updated.endswith(f"{ROADMAP_END}\noutro\n")
    assert "old table" not in updated
    assert roadmap_markdown() in updated


def test_update_readme_without_markers_fails() -> None:
    """A README missing the markers is reported, not silently overwritten."""
    with pytest.raises(ValueError):
        update_readme("no markers here")


def test_committed_readme_roadmap_is_up_to_date() -> None:
    """The README in the repo matches the task list; rerun tools/progress.py if not."""
    readme = README_PATH.read_text(encoding="utf-8")
    assert update_readme(readme) == readme
