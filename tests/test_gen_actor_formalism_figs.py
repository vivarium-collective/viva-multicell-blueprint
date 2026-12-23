"""Smoke / determinism test for the actor-formalism figure generator."""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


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
