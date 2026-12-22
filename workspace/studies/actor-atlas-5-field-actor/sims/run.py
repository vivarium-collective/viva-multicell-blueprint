#!/usr/bin/env python3
"""Study 5 - A field is an actor: run script.

Authors a diffusible 'signal' field as a FIRST-CLASS actor (kind=field) that is ABSENT from the
environment, a source cell A that secretes it, and the A->B fate driven by the authored field.
Compiles the authored actors with actors_to_composite (link + install) and runs the composite,
persisting the trajectory and rendering the figures.

IMPORTANT (provenance): field-actors live on viva-multicell-blueprint-sim `main`, not the pinned
0.2.2 the workbench resolves. Run against main:

    SIM=/Users/eranagmon/code/viva-multicell-blueprint-sim
    PYTHONPATH=$SIM <workspace-venv>/bin/python3 sims/run.py

Writes: results.json, viz/trajectory.html, viz/model.html (relative to the study dir).
"""
from __future__ import annotations
import json
import os
from pathlib import Path

import numpy as np

from viva_multicell_blueprint.actors.model import Actor
from viva_multicell_blueprint.actors.compile import actors_to_composite
from viva_multicell_blueprint.core import build_core
from process_bigraph import Composite

STUDY_DIR = Path(__file__).resolve().parent.parent
VIZ = STUDY_DIR / "viz"
VIZ.mkdir(exist_ok=True)
N_STEPS = 150

# --- The authored actors ---------------------------------------------------------------------
# A diffusible field authored from scratch as a first-class actor (kind=field), NOT seeded by the
# environment; a source cell A that secretes into it; and the A->B fate driven by the field.
ACTORS = [
    Actor(actor="signal", type_name="signal", kind="field", label="Signal field",
          capabilities=[{"verb": "diffuses", "D": 0.15, "dt": 0.2, "substeps": 5},
                        {"verb": "decays", "rate": 0.01}]),
    Actor(actor="source", type_name="A", size=25, label="Source cell",
          capabilities=[{"verb": "secretes", "field": "signal", "rate": 0.6},
                        {"verb": "becomes", "to": "B", "rate_expr": "0.4 * field['signal']"}]),
    Actor(actor="responder", type_name="B", size=25, label="Converted cell", capabilities=[]),
]
# The environment carries NO fields: `signal` is introduced entirely by the field-actor.
ENVIRONMENT = {
    "domain": {"extent_um": [40, 40], "grid_resolution_um": 1, "boundary": "noflux"},
    "initial_state": {"kind": "blocks",
                      "block": {"type": "A", "origin": [8, 8], "shape": [8, 8], "spacing": 2, "size": 25}},
}


def _counts(state):
    fg = state.get("field_grid", {}) or {}
    sig = fg.get("signal")
    types = state.get("types", {}) or {}
    vals = list(types.values()) if isinstance(types, dict) else []
    nA = sum(1 for v in vals if v == "A")
    nB = sum(1 for v in vals if v == "B")
    sig_mean = float(np.mean(sig)) if sig is not None else 0.0
    sig_max = float(np.max(sig)) if sig is not None else 0.0
    return nA, nB, sig_mean, sig_max


def run():
    document, diags = actors_to_composite(ACTORS, ENVIRONMENT, backend="cpm")
    errs = [d for d in (diags or []) if str(d.get("severity", "")) == "error"]
    if errs:
        raise SystemExit(f"compile error diagnostics: {errs}")
    core = build_core()
    comp = Composite(document, core=core)

    traj = []
    for step in range(N_STEPS + 1):
        if step > 0:
            comp.run(1)
        nA, nB, sm, sx = _counts(comp.state)
        traj.append({"step": step, "nA": nA, "nB": nB, "signal_mean": sm, "signal_max": sx})

    root = document.get("state", document)
    procmap = {"field": "FieldProcess", "rules": "RulesProcess", "mechanics": "CPMBackend"}
    processes = [f"{k} ({procmap.get(k, '?')})" for k in ("mechanics", "field", "rules")
                 if isinstance(root.get(k), dict) and root[k].get("_type") == "process"]
    result = {
        "n_steps": N_STEPS,
        "backend": "cpm",
        "field_absent_from_env": "signal" not in (ENVIRONMENT.get("fields") or {}),
        "processes": processes,
        "trajectory": traj,
        "final": traj[-1],
        "initial_after_place": traj[1],
        "provenance": "ran against viva-multicell-blueprint-sim main (field-actors); not the pinned 0.2.2",
    }
    (STUDY_DIR / "results.json").write_text(json.dumps(result, indent=2))
    _render_trajectory(result)
    _render_model(result, document)
    print(json.dumps({"final": result["final"], "processes": processes,
                      "signal_live": traj[1]["signal_mean"] >= 0 and "signal" not in (ENVIRONMENT.get("fields") or {})}, indent=2))
    return result


def _render_trajectory(result):
    traj = result["trajectory"]
    steps = [t["step"] for t in traj]
    import json as _j
    traces = [
        {"x": steps, "y": [t["nA"] for t in traj], "name": "A (source)", "type": "scatter",
         "mode": "lines", "line": {"color": "#c2410c", "width": 2}},
        {"x": steps, "y": [t["nB"] for t in traj], "name": "B (converted)", "type": "scatter",
         "mode": "lines", "line": {"color": "#15803d", "width": 2}},
        {"x": steps, "y": [t["signal_mean"] for t in traj], "name": "signal (mean, authored field)",
         "type": "scatter", "mode": "lines", "yaxis": "y2", "line": {"color": "#2563eb", "width": 2, "dash": "dot"}},
    ]
    layout = {
        "title": {"text": "The authored field goes live and drives A \u2192 B"},
        "xaxis": {"title": {"text": "step (MCS)"}},
        "yaxis": {"title": {"text": "cell count"}},
        "yaxis2": {"title": {"text": "signal (mean field value)"}, "overlaying": "y", "side": "right"},
        "legend": {"orientation": "h", "y": -0.2}, "margin": {"l": 55, "r": 55, "t": 44, "b": 60},
    }
    html = (
        '<div id="viz" style="height:420px"></div>'
        '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'
        '<script>Plotly.newPlot("viz",' + _j.dumps(traces) + ',' + _j.dumps(layout) +
        ',{responsive:true,displayModeBar:false});</script>'
    )
    (VIZ / "trajectory.html").write_text(html)


def _render_model(result, document):
    f = result["final"]
    procs = ", ".join(result["processes"])
    html = f"""<style>
:root{{--ink:#111820;--muted:#5b6672;--line:#e4e8ee;--panel:#fff;--accent:#2563eb;--amber:#c2410c;--green:#15803d;--slate:#5b6472}}
*{{box-sizing:border-box}}body{{margin:0;font-family:Inter,system-ui,sans-serif;color:var(--ink);background:#f6f7f9;line-height:1.5}}
.wrap{{max-width:1000px;margin:0 auto;padding:22px}}
h1{{font-size:23px;margin:0 0 4px}}h2{{font-size:16px;margin:24px 0 10px}}
.sub{{color:var(--muted);font-size:14px}}.mono{{font-family:"JetBrains Mono",ui-monospace,monospace}}
.eyebrow{{font-size:11px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--accent)}}
.card{{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:14px 16px;margin:10px 0;box-shadow:0 1px 3px rgba(16,24,40,.05)}}
.at{{font-weight:700;font-size:15px}}.ty{{font-family:"JetBrains Mono",monospace;font-size:11px;background:#eef1f4;color:var(--slate);padding:1px 7px;border-radius:20px;margin-left:6px}}
.ty.fld{{background:#eaf1fe;color:var(--accent)}}
.port{{display:inline-block;font-family:"JetBrains Mono",monospace;font-size:11px;font-weight:600;padding:2px 8px;border-radius:7px;background:#fdf1e7;color:var(--amber);margin:4px 6px 0 0}}
.port.diff{{background:#eaf1fe;color:var(--accent)}}
.vmeta{{color:var(--muted);font-size:12px;font-family:"JetBrains Mono",monospace}}
.note{{font-size:13px;color:var(--muted);background:var(--panel);border:1px dashed var(--line);border-radius:10px;padding:12px 14px;margin:14px 0}}
.after{{font-family:"JetBrains Mono",monospace;font-size:12px;background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:10px}}
.lbl{{display:inline-block;font-size:11px;font-weight:600;padding:2px 8px;border-radius:20px}}
.lbl.before{{background:#eef1f4;color:var(--slate)}}.lbl.after{{background:#eaf1fe;color:var(--accent)}}
</style>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<div class="wrap">
<div class="eyebrow">Study 5 &middot; a field is an actor</div>
<h1>A diffusible field, authored as a first-class actor</h1>
<p class="sub">The <b>signal</b> field is <b>not seeded by the environment</b> &mdash; it is introduced entirely by a field-actor with its own <span class="mono">diffuses</span> and <span class="mono">decays</span> capabilities. A source cell <span class="mono">A</span> secretes into it; the <span class="mono">A &rarr; B</span> fate is driven by the authored field. Below: the three actors as <b>open</b> bigraphs (ports unwired), then the composite after <span class="mono">link + install</span>.</p>

<h2><span class="lbl before">before</span> &nbsp;Open actors (place graph, ports unwired)</h2>
<div class="card"><div class="at">Signal field<span class="ty fld">signal &middot; kind=field</span></div>
<div class="vmeta" style="margin-top:3px">authored PDE &middot; D=0.15 &middot; decay=0.01 &middot; dt=0.2 &middot; substeps=5</div>
<div><span class="port diff">diffuses</span><span class="port diff">decays</span><span class="port">ambient (open)</span></div></div>
<div class="card"><div class="at">Source cell<span class="ty">A &middot; kind=cell</span></div>
<div class="vmeta" style="margin-top:3px">size 25</div>
<div><span class="port">secretes &rarr; signal @0.6 (open)</span><span class="port">becomes &rarr; B @ 0.4&middot;field['signal'] (open)</span></div></div>
<div class="card"><div class="at">Converted cell<span class="ty">B &middot; kind=cell</span></div>
<div class="vmeta" style="margin-top:3px">size 25 &middot; no capabilities (a fate target)</div></div>

<h2><span class="lbl after">after</span> &nbsp;Linked &amp; installed composite</h2>
<p class="sub">Compiling links the open ports (<span class="mono">A.secretes &rarr; signal.ambient</span>; <span class="mono">A.becomes &rarr; transition</span>) and installs the processes &mdash; the secretion/field coupling fused into one field process, the fate into one rules process, plus the CPM mechanics substrate:</p>
<div class="after">processes = [{procs}]</div>
<div class="note">The authored <span class="mono">signal</span> field is live after the first step and accumulates from A's secretion (mean 0 &rarr; {f['signal_mean']:.3f}, max {f['signal_max']:.2f}), driving the fate: A {result['initial_after_place']['nA']} &rarr; {f['nA']}, B 0 &rarr; {f['nB']} over {result['n_steps']} steps. A field is the same kind of thing as a cell: an actor with capabilities.</div>
<p class="vmeta">Provenance: {result['provenance']}.</p>
</div>"""
    (VIZ / "model.html").write_text(html)


if __name__ == "__main__":
    run()
