#!/usr/bin/env python
"""Generate the actor -> process-bigraph formalism figures for actor-library-atlas.

Patterned on ``gen_atlas_viz.py``. For each study it loads the real library actors,
runs the real ``actors_to_blueprint`` on the composition (onto the Sego start-from
environment), computes provenance pi, builds curated graph_dicts
(``viva_multicell_blueprint.actors.formalism_figs``), and renders them with the
extended bigraph-viz (sites/templates/``plot_rewrite``) into deterministic SVGs plus
a self-contained HTML wrapper per study.

Figures per composing study (spec section 8):
  - before: the composed cast as an open bigraph, holes still open;
  - after:  the closed executable composite (no holes);
  - sigma:  the assumption surface Sigma, each element styled by its provenance class;
  - rewrite-<actor>-<verb>: each becomes/kills capability as a redex => reactum pair.
Study 0 (library) draws each actor as a parametric open bigraph with its holes.
Study 4 (backends) draws the one substrate hole plugged three ways (CPM/vertex/munk).

Usage:
  PYTHONPATH=$(pwd) .venv/bin/python scripts/gen_actor_formalism_figs.py [--study SLUG] [--out DIR]
With no --out the figures are written into each study's ``viz/`` dir.
"""
from __future__ import annotations

import argparse
import html
import pathlib

import yaml

from bigraph_viz import plot_rewrite
from bigraph_viz.visualize_types import get_graphviz_fig
from viva_multicell_blueprint.actors import actors_to_blueprint, load_actor
from viva_multicell_blueprint.actors.formalism_figs import (
    actor_open_bigraph,
    composite_after,
    composition_before,
    sigma_panel,
    verb_rewrite,
)
from viva_multicell_blueprint.actors.provenance_class import (
    assumption_surface,
    classify_blueprint,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUEPRINTS = ROOT / "workspace" / "blueprints"
STUDIES_DIR = ROOT / "workspace" / "studies"
SEGO_ENV = "influenza_sego2022.yaml"

LIBRARY = ["epithelium", "phagocyte", "cytotoxic_lymphocyte"]
BACKENDS = ["cpm", "vertex", "munk"]

# study slug -> (cast actor ids, kind). The cast is the study's progressive
# composition; kind selects the figure set.
STUDIES: dict[str, dict] = {
    "actor-atlas-0-library": {"cast": LIBRARY, "kind": "library"},
    "actor-atlas-1-epithelium": {"cast": ["epithelium"], "kind": "compose"},
    "actor-atlas-2-innate": {"cast": ["epithelium", "phagocyte"], "kind": "compose"},
    "actor-atlas-3-adaptive": {"cast": LIBRARY, "kind": "compose"},
    "actor-atlas-4-backends": {"cast": LIBRARY, "kind": "backends"},
}

_REWRITE_VERBS = ("becomes", "kills")


def _env() -> dict:
    return yaml.safe_load((BLUEPRINTS / SEGO_ENV).read_text())


def _svg(graph_dict) -> str:
    """Render a graph_dict to deterministic SVG text via the extended bigraph-viz."""
    return get_graphviz_fig(graph_dict).pipe(format="svg").decode("utf-8")


def _rewrite_svg(left, right, label) -> str:
    return plot_rewrite(left, right, label=label).pipe(format="svg").decode("utf-8")


def _substrate_figures(cast, env) -> list[tuple[str, str, str]]:
    """Study 4: the substrate hole, open, then plugged by each backend.

    Returns (name, caption, svg). The open figure marks the backend as a site;
    each plugged figure binds it with the backend's name.
    """
    bp = actors_to_blueprint(cast, env).blueprint
    cells = [{"name": ct["name"], "path": ("cell_types", ct["name"]), "value": None, "type": "cell"}
             for ct in bp.get("cell_types") or []]

    def frame(backend):
        # the label is the path leaf, so carry the backend name there: the open
        # hole reads "mechanics" (dashed), each plugged variant reads its backend.
        if backend is None:
            node = {"name": "mechanics", "path": ("mechanics",), "value": None,
                    "type": "backend", "site": True}
        else:
            node = {"name": backend, "path": (f"mechanics[{backend}]",), "value": backend,
                    "type": "backend"}
        return {"state_nodes": cells + [node], "process_nodes": []}

    figs = [("substrate-open", "The one substrate hole, unplugged (mechanics)", _svg(frame(None)))]
    for backend in BACKENDS:
        figs.append((f"substrate-{backend}", f"Substrate plugged: {backend}", _svg(frame(backend))))
    return figs


def _figures_for(slug: str) -> list[tuple[str, str, str]]:
    """Build every (name, caption, svg) figure for a study."""
    cfg = STUDIES[slug]
    env = _env()
    cast = [load_actor(a) for a in cfg["cast"]]
    figs: list[tuple[str, str, str]] = []

    if cfg["kind"] == "library":
        for actor in cast:
            cap = f"{actor.actor} ({actor.type_name}) as an open bigraph, holes drawn"
            figs.append((f"actor-{actor.actor}", cap, _svg(actor_open_bigraph(actor))))
        return figs

    figs.append(("before", "Composed cast as an open bigraph (holes open)", _svg(composition_before(cast, env))))
    figs.append(("after", "Closed executable composite (every hole filled)", _svg(composite_after(cast, env))))
    figs.append(("sigma", "Assumption surface \u03a3 (environment = site, compile_default = template)", _svg(sigma_panel(cast, env))))

    for actor in cast:
        for cap in actor.capabilities:
            if cap.get("verb") in _REWRITE_VERBS:
                left, right, label = verb_rewrite(actor, cap)
                name = f"rewrite-{actor.actor}-{cap['verb']}"
                figs.append((name, f"{actor.type_name}: {label} (redex \u21d2 reactum)", _rewrite_svg(left, right, label)))

    if cfg["kind"] == "backends":
        figs.extend(_substrate_figures(cast, env))

    return figs


def _sigma_note(slug: str) -> str:
    """A one-line honest Sigma summary for the wrapper (environment + compile_default count)."""
    cfg = STUDIES[slug]
    if cfg["kind"] == "library":
        return "The library actors are open fragments; their holes are filled only once composed."
    env = _env()
    cast = [load_actor(a) for a in cfg["cast"]]
    bp = actors_to_blueprint(cast, env).blueprint
    sigma = assumption_surface(classify_blueprint(cast, env, bp))
    return (f"\u03a3 has {len(sigma)} elements for this cast \u2014 preserved Sego biology the "
            f"actors lean on but do not author (purity is the limit \u03a3 \u2192 \u2205).")


def _wrapper_html(slug: str, figs: list[tuple[str, str, str]]) -> str:
    """A self-contained page inlining the SVGs with captions and a legend."""
    blocks = []
    for name, caption, svg in figs:
        blocks.append(
            f'<figure style="margin:1.5rem 0">\n{svg}\n'
            f'<figcaption style="font:13px/1.4 system-ui;color:#334155;margin-top:.4rem">'
            f'{html.escape(caption)}</figcaption>\n</figure>'
        )
    legend = (
        '<p style="font:13px/1.5 system-ui;color:#475569">'
        'Legend: a <b>dashed</b> node is an open <b>site</b> (a hole &#9633; a capability '
        'declares but does not bind); a <b>filled</b> node is a <b>template</b> the compiler '
        'injects. Provenance classes: actor, composition, substrate, environment, compile_default.</p>'
    )
    return (
        f'<!DOCTYPE html><html><head><meta charset="utf-8">'
        f'<title>{html.escape(slug)} \u2014 formalism figures</title></head>'
        f'<body style="max-width:900px;margin:2rem auto;padding:0 1rem">'
        f'<h1 style="font:600 20px system-ui">{html.escape(slug)} \u2014 actor \u2192 process-bigraph figures</h1>'
        f'<p style="font:14px/1.5 system-ui;color:#334155">{html.escape(_sigma_note(slug))}</p>'
        f'{legend}\n' + "\n".join(blocks) + '</body></html>'
    )


def _out_dir(slug: str, out: pathlib.Path | None) -> pathlib.Path:
    return out if out is not None else (STUDIES_DIR / slug / "viz")


def generate(slug: str, out: pathlib.Path | None) -> int:
    figs = _figures_for(slug)
    outdir = _out_dir(slug, out)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, _caption, svg in figs:
        (outdir / f"{slug}-{name}.svg").write_text(svg, encoding="utf-8")
    (outdir / f"{slug}-formalism.html").write_text(_wrapper_html(slug, figs), encoding="utf-8")
    return len(figs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", help="one study slug; default: all")
    ap.add_argument("--out", type=pathlib.Path, help="output dir; default: each study's viz/")
    args = ap.parse_args(argv)

    slugs = [args.study] if args.study else list(STUDIES)
    for slug in slugs:
        if slug not in STUDIES:
            raise SystemExit(f"unknown study {slug!r}; have {list(STUDIES)}")
        n = generate(slug, args.out)
        print(f"{slug}: wrote {n} figures to {_out_dir(slug, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
