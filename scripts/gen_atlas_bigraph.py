#!/usr/bin/env python3
"""Regenerate the actor-atlas studies' *bigraph* figures from real bigraph-viz.

The atlas study pages (``viz/model.html`` for studies 1-3, ``viz/library.html`` for
study 0) show a **before -> after** pair: the abstract *actor form* and the
*executable composite* after ``compile()``. Those SVGs were hand-aged bigraph-viz
output rendered WITHOUT store types or values -- the reviewer flagged the result as
"looking funny" and asked for the values. This script re-renders both panels with
``show_values=True, show_types=True`` (so every store shows ``value:`` / ``type:``)
straight from the live tool, and splices the two fresh ``<svg>`` blocks back into the
bespoke page, leaving all surrounding prose/actorcards intact.

Faithful by design: the "after" panel is the literal ``compile(blueprint)`` composite
(every process + store, fields merged in ``field_grid`` exactly as it runs). The page's
lightbox makes the wide graph zoomable.

Run (needs the field-actors package on the path so the actor form lifts fields too):
  PYTHONPATH=<viva-multicell-blueprint-sim worktree> \
    <venv>/bin/python scripts/gen_atlas_bigraph.py [study-slug ...]
  (no args => all four atlas studies)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

from viva_multicell_blueprint.compile import compile as compile_blueprint
from viva_multicell_blueprint.composites.sego import _load_blueprint
from viva_multicell_blueprint.core import build_core

try:  # field-actors lift (Piece 1); the actor form shows fields when present
    from viva_multicell_blueprint.actors.reverse import blueprint_to_actors
except Exception:  # pragma: no cover - older package without the reverse lift
    blueprint_to_actors = None

import bigraph_viz as bv

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "workspace" / "studies"

# study slug -> config. mode "pair": before (actor form) -> after (compiled) in model.html.
# mode "catalog": one actor-form figure per library actor, in page order, in library.html.
ATLAS = {
    "actor-atlas-0-library": {
        "file": "library.html", "mode": "catalog",
        # page order of the <h2> cards: Epithelial cell, Phagocyte, Cytotoxic lymphocyte
        "actors": ["epithelium", "phagocyte", "cytotoxic_lymphocyte"],
    },
    "actor-atlas-1-epithelium": {
        "file": "model.html", "mode": "pair",
        "blueprint": "workspace/blueprints/atlas_1_epithelium.yaml"},
    "actor-atlas-2-innate": {
        "file": "model.html", "mode": "pair",
        "blueprint": "workspace/blueprints/atlas_2_innate.yaml"},
    "actor-atlas-3-adaptive": {
        "file": "model.html", "mode": "pair",
        "blueprint": "workspace/blueprints/atlas_3_adaptive.yaml"},
}

_SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def _render_svg(state: dict, core, out_dir: Path, stem: str) -> str:
    """Render ``state`` to an SVG with types+values and return the SVG markup."""
    bv.plot_bigraph(
        state, core=core, out_dir=str(out_dir), filename=stem, file_format="svg",
        show_values=True, show_types=True, significant_digits=3,
        remove_process_place_edges=True,
    )
    svg = (out_dir / f"{stem}.svg").read_text(encoding="utf-8")
    # Strip the XML prolog/doctype so it inlines cleanly into the page.
    svg = svg[svg.index("<svg"):]
    return svg.strip()


def _actor_form_state(blueprint_dict: dict) -> dict:
    """The abstract actor form: tissue > cell-type actors carrying capabilities, and
    (when the package lifts them) field actors, as a nested bigraph with typed values."""
    if blueprint_to_actors is not None:
        actors = [a if isinstance(a, dict) else a.to_dict()
                  for a in blueprint_to_actors(blueprint_dict)]
    else:
        actors = []
    tissue: dict = {}
    fields: dict = {}
    for a in actors:
        caps = {}
        for cap in a.get("capabilities", []):
            verb = cap.get("verb")
            caps[verb] = {k: v for k, v in cap.items() if k != "verb"}
        node = {"type": a.get("type_name", a.get("actor"))}
        if a.get("size") is not None:
            node["size"] = a["size"]
        node.update(caps)
        if a.get("kind") == "field":
            fields[a.get("type_name", a.get("actor"))] = node
        else:
            tissue[a.get("type_name", a.get("actor"))] = node
    state: dict = {"tissue": tissue}
    if fields:
        state["fields"] = fields
    return state


def _single_actor_state(actor: dict) -> dict:
    """One library actor as a form bigraph: its type_name node carrying size + each
    capability (verb -> its params) as typed, valued sub-stores."""
    node: dict = {"type": actor.get("type_name", actor.get("actor"))}
    if actor.get("size") is not None:
        node["size"] = actor["size"]
    for cap in actor.get("capabilities", []):
        verb = cap.get("verb")
        node[verb] = {k: v for k, v in cap.items() if k != "verb"}
    return {actor.get("actor", actor.get("type_name")): node}


def _splice_many(html: str, svgs_new: list[str]) -> str:
    """Replace the page's <svg>...</svg> blocks in order with ``svgs_new`` (same count)."""
    spans = list(_SVG_RE.finditer(html))
    if len(spans) != len(svgs_new):
        raise SystemExit(f"expected {len(svgs_new)} <svg> blocks to replace, found {len(spans)}")
    out, last = [], 0
    for m, new in zip(spans, svgs_new):
        out.append(html[last:m.start()]); out.append(new); last = m.end()
    out.append(html[last:])
    return "".join(out)


def _cleanup(out_dir: Path, stems: list[str]) -> None:
    for stem in stems:
        for ext in ("", ".svg"):
            p = out_dir / f"{stem}{ext}"
            if p.exists():
                p.unlink()


def regenerate(slug: str) -> None:
    cfg = ATLAS[slug]
    page = STUDIES / slug / "viz" / cfg["file"]
    if not page.exists():
        raise SystemExit(f"{page} missing")
    core = build_core()
    out_dir = STUDIES / slug / "viz"

    if cfg["mode"] == "catalog":
        from viva_multicell_blueprint.actors.library import load_actor
        svgs, stems = [], []
        for i, aslug in enumerate(cfg["actors"]):
            a = load_actor(aslug)
            a = a if isinstance(a, dict) else a.to_dict()
            stem = f"_bigraph_actor{i}"
            svgs.append(_render_svg(_single_actor_state(a), core, out_dir, stem))
            stems.append(stem)
        new_html = _splice_many(page.read_text(encoding="utf-8"), svgs)
        page.write_text(new_html, encoding="utf-8")
        _cleanup(out_dir, stems)
        print(f"{slug}: regenerated {cfg['file']} "
              f"({len(cfg['actors'])} library actor forms, types+values)")
        return

    # mode "pair": actor form (before) -> compiled composite (after)
    bp_dict = yaml.safe_load((ROOT / cfg["blueprint"]).read_text())
    before_state = _actor_form_state(bp_dict)
    after_state = compile_blueprint(_load_blueprint(bp_dict), backend="cpm")["state"]
    before_svg = _render_svg(before_state, core, out_dir, "_bigraph_before")
    after_svg = _render_svg(after_state, core, out_dir, "_bigraph_after")
    new_html = _splice_many(page.read_text(encoding="utf-8"), [before_svg, after_svg])
    page.write_text(new_html, encoding="utf-8")
    _cleanup(out_dir, ["_bigraph_before", "_bigraph_after"])
    print(f"{slug}: regenerated {cfg['file']} "
          f"(before: {len(before_state.get('tissue', {}))} cells"
          f"{', ' + str(len(before_state['fields'])) + ' fields' if before_state.get('fields') else ''}; "
          f"after: compiled composite with types+values)")


def main(argv: list[str]) -> None:
    slugs = argv or list(ATLAS)
    bad = [s for s in slugs if s not in ATLAS]
    if bad:
        raise SystemExit(f"unknown atlas study slug(s): {bad}; known: {list(ATLAS)}")
    for slug in slugs:
        regenerate(slug)


if __name__ == "__main__":
    main(sys.argv[1:])
