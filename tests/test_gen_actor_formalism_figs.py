"""Smoke / determinism test for the actor-formalism figure generator."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _plot_rewrite_available() -> bool:
    """The figure generator renders capability rewrites via ``bigraph_viz.plot_rewrite``,
    which ships in the bigraph-viz *formalism* dev branch but not in the released
    ``bigraph-viz==2.0.3`` the lockfile pins. The figures themselves are committed under
    each study's ``viz/``; these tests only re-derive them, so they are skipped where the
    dev symbol is unavailable (e.g. CI on the pinned release) rather than failing."""
    try:
        from bigraph_viz import plot_rewrite  # noqa: F401
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _plot_rewrite_available(),
    reason="needs bigraph_viz.plot_rewrite (bigraph-viz formalism dev branch); "
    "released bigraph-viz==2.0.3 lacks it. Committed figures are unaffected.",
)


def _run(out, study="actor-atlas-1-epithelium"):
    subprocess.run(
        [sys.executable, "scripts/gen_actor_formalism_figs.py", "--study", study, "--out", str(out)],
        check=True,
        cwd=ROOT,
        env={"PYTHONPATH": "."} | dict(os.environ),
    )


def test_generator_is_deterministic(tmp_path):
    _run(tmp_path / "a")
    _run(tmp_path / "b")
    a = sorted((tmp_path / "a").rglob("*.svg"))
    b = sorted((tmp_path / "b").rglob("*.svg"))
    assert a and len(a) == len(b)
    for fa, fb in zip(a, b):
        assert fa.read_bytes() == fb.read_bytes(), f"non-deterministic: {fa.name}"


def test_generator_emits_the_figure_set(tmp_path):
    _run(tmp_path / "s", study="actor-atlas-2-innate")
    names = {p.stem for p in (tmp_path / "s").rglob("*.svg")}
    assert any("before" in n for n in names), "missing the open 'before' bigraph"
    assert any("after" in n for n in names), "missing the closed 'after' composite"
    assert any("sigma" in n for n in names), "missing the Σ panel"
    assert any("rewrite" in n for n in names), "missing a capability rewrite panel"


def test_library_study_draws_each_actor_with_holes(tmp_path):
    _run(tmp_path / "lib", study="actor-atlas-0-library")
    svgs = list((tmp_path / "lib").rglob("*.svg"))
    assert len(svgs) >= 3, "the library study draws each of the three actors"
    # a hole renders as a dashed stroke -> stroke-dasharray in the SVG
    assert any("stroke-dasharray" in p.read_text() for p in svgs), "actor open bigraphs must draw holes"
