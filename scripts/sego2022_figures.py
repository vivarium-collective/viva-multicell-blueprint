#!/usr/bin/env python3
"""Figures + summaries for the Sego 2022 baseline studies (from results/runs/*.npz).

  python scripts/sego2022_figures.py fig3    # etc: fig2 fig3 fig4 fig5 fig6 fig7

Time-series panels follow the paper's layout (log y, days on x): every replica as a
thin line in one series hue, the source's ODE-only reference as the dark line. Spatial
panels follow the paper's cell-type colours (so they can be compared side by side
with the published figure); fields use one sequential hue, scaled 0 -> per-field
maximum (the maximum is printed, as in Fig 6). Each figure also writes
results/summary_<tag>.json with the quantities its study's behaviour tests read.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
STUDIES = WS / "workspace" / "studies"

SERIES = "#257de0"        # categorical slot 1 (replicas)
INK = "#191919"           # text-primary (ODE reference)
INK2 = "#666666"
# the paper's cell-type legend (Figs 3, 4, 6) -- kept for side-by-side comparison
TYPE_COLORS = {0: "#000000", 1: "#1f3fff", 2: "#ff2020", 3: "#000000",
               4: "#a0332f", 5: "#a8d8ea", 6: "#8be08b"}
TYPE_LABEL = {1: "Uninfected", 2: "Infected", 3: "Dead", 4: "Macrophage", 5: "NK cell", 6: "CD8+ T cell"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

PANELS = [("Uninfected cells", "H"), ("Infected cells", "I"), ("Dead cells", "D"),
          ("Extracellular virus", "V"), ("APCs", "P"), ("Macrophages", "M"),
          ("NK cells", "K"), ("CD8+ T cells", "E"), ("Chemokines", "C"),
          ("Type 1 interferon", "F"), ("Antibodies", "A"), ("IL-10", "L")]


# ----------------------------------------------------------------- loading
def load_runs(study: str, tag: str) -> list[dict]:
    out = []
    for f in sorted((STUDIES / study / "results" / "runs" / tag).glob("rep*.npz")):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        series = {k[2:]: z[k] for k in z.files if k.startswith("s_")}
        snaps = []
        for i in range(meta.get("n_snapshots", 0)):
            snaps.append({k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"snap{i}_")})
        out.append({"meta": meta, "series": series, "snapshots": snaps})
    return out


def load_ode(study: str, tag: str) -> dict | None:
    f = STUDIES / study / "results" / f"ode_{tag}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ----------------------------------------------------------------- summaries
def summarize(runs: list[dict], ode: dict | None, n_epi: int) -> dict:
    reps = []
    for r in runs:
        s, m = r["series"], r["meta"]
        H = s["H"]
        t = s["t_days"]
        rec = {"seed": m["seed"], "stop": m["stop"], "final_day": float(t[-1]),
               "min_uninfected": float(H.min()), "final_uninfected": float(H[-1]),
               "peak_infected": float(s["I"].max()), "t_peak_infected": float(t[int(s["I"].argmax())]),
               "peak_virus": float(np.nanmax(s["V"])), "t_peak_virus": float(t[int(np.nanargmax(s["V"]))]),
               "lethal": bool(m["stop"] == "lethal" or (H[-1] == 0 and s["I"][-1] == 0)),
               "ever_infected": bool(s["I"].max() > s["I"][0] or s["D"].max() > 0)}
        reps.append(rec)
    out = {"n_replicas": len(reps), "n_epithelial": n_epi, "replicas": reps}
    if reps:
        out["lethal_fraction"] = float(np.mean([r["lethal"] for r in reps]))
        out["min_uninfected_range"] = [min(r["min_uninfected"] for r in reps), max(r["min_uninfected"] for r in reps)]
        out["peak_infected_median"] = float(np.median([r["peak_infected"] for r in reps]))
        out["peak_virus_median"] = float(np.median([r["peak_virus"] for r in reps]))
        out["t_peak_infected_median"] = float(np.median([r["t_peak_infected"] for r in reps]))
    if ode:
        H = np.asarray(ode["H"]); t = np.asarray(ode["t_days"])
        below = np.flatnonzero(H < 1)
        out["ode"] = {"t_uninfected_below_1": float(t[below[0]]) if below.size else None,
                      "peak_infected": float(np.max(ode["I"])), "t_peak_infected": float(t[int(np.argmax(ode["I"]))]),
                      "peak_virus": float(np.max(ode["V"])), "t_peak_virus": float(t[int(np.argmax(ode["V"]))])}
    return out


# ----------------------------------------------------------------- time series
def timeseries_html(columns: list[tuple[str, list[dict], dict | None]], panels, title: str,
                    note: str, out: Path, max_days: float | None = None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    ncol = len(columns)
    nrow = len(panels)
    if ncol == 1 and nrow > 4:                       # Fig 3B style grid: 4 columns
        cols = 4
        rows = int(np.ceil(nrow / cols))
        grid = [(i // cols + 1, i % cols + 1) for i in range(nrow)]
        titles = [p[0] for p in panels]
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles,
                            horizontal_spacing=0.06, vertical_spacing=0.09)
        cells = [(columns[0], p, rc) for p, rc in zip(panels, grid)]
    else:
        fig = make_subplots(rows=nrow, cols=ncol, column_titles=[c[0] for c in columns],
                            row_titles=[p[0] for p in panels], shared_xaxes=True,
                            horizontal_spacing=0.025, vertical_spacing=0.035)
        cells = [(columns[j], panels[i], (i + 1, j + 1)) for i in range(nrow) for j in range(ncol)]
    first_rep, first_ode = True, True
    for (label, runs, ode), (pname, key), (r, c) in cells:
        for run in runs:
            s = run["series"]
            y = np.asarray(s[key], dtype=float)
            y = np.where(y > 0, y, np.nan)
            fig.add_trace(go.Scatter(x=s["t_days"], y=y, mode="lines",
                                     line=dict(color=SERIES, width=1), opacity=0.45,
                                     name="spatial model (replicas)", legendgroup="rep",
                                     showlegend=first_rep,
                                     hovertemplate=f"{pname}<br>replica {run['meta']['seed']}<br>"
                                                   "day %{x:.2f}: %{y:.3g}<extra></extra>"),
                          row=r, col=c)
            first_rep = False
        if ode is not None and key in ode:
            y = np.asarray(ode[key], dtype=float)
            y = np.where(y > 0, y, np.nan)
            fig.add_trace(go.Scatter(x=ode["t_days"], y=y, mode="lines", line=dict(color=INK, width=2),
                                     name="ODE model (reference)", legendgroup="ode", showlegend=first_ode,
                                     hovertemplate=f"{pname} (ODE)<br>day %{{x:.2f}}: %{{y:.3g}}<extra></extra>"),
                          row=r, col=c)
            first_ode = False
    fig.update_yaxes(type="log", gridcolor="#e6e6e6", zeroline=False, exponentformat="power",
                     tickfont=dict(size=10, color=INK2))
    fig.update_xaxes(gridcolor="#e6e6e6", zeroline=False, tickfont=dict(size=10, color=INK2),
                     range=[0, max_days] if max_days else None)
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK)),
                      template="plotly_white", hovermode="closest",
                      height=max(420, 190 * (int(np.ceil(nrow / 4)) if ncol == 1 and nrow > 4 else nrow)),
                      width=max(900, 230 * (4 if ncol == 1 and nrow > 4 else ncol)),
                      legend=dict(orientation="h", y=1.04, x=1, xanchor="right", font=dict(color=INK)),
                      margin=dict(l=60, r=40, t=90, b=60),
                      annotations=list(fig.layout.annotations) + [dict(
                          text=note, xref="paper", yref="paper", x=0, y=-0.08, showarrow=False,
                          align="left", font=dict(size=11, color=INK2))])
    fig.write_html(out, include_plotlyjs="cdn", full_html=True)


# ----------------------------------------------------------------- spatial
def _type_rgb(grid: np.ndarray) -> np.ndarray:
    lut = np.zeros((8, 3), dtype=np.uint8)
    for k, h in TYPE_COLORS.items():
        lut[k] = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    return lut[grid.T[::-1]]        # x right, y up


def _field_rgb(f: np.ndarray, vmax: float) -> np.ndarray:
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    v = np.clip(f.T[::-1] / (vmax if vmax > 0 else 1.0), 0, 1)
    return (cmap(v)[..., :3] * 255).astype(np.uint8)


def snapshot_html(snaps: list[dict], rows: list[str], title: str, note: str, out: Path,
                  field_labels: dict | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = len(snaps)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 2.3 * len(rows) + 0.6), squeeze=False)
    for i, row in enumerate(rows):
        vmax = None
        if row.startswith("field_"):
            vmax = max(float(np.max(s[row])) for s in snaps if row in s) or 1.0
        for j, s in enumerate(snaps):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            if row in s and s[row] is not None:
                img = _type_rgb(s[row]) if not row.startswith("field_") else _field_rgb(s[row], vmax)
                ax.imshow(img, interpolation="nearest")
            if i == 0:
                ax.set_title(f"{round(float(s["t_days"]), 2):g} days", fontsize=10, color=INK)
            if j == 0:
                lab = (field_labels or {}).get(row, row.replace("field_", "").replace("_z0", ""))
                ax.set_ylabel(lab, fontsize=10, color=INK)
            if j == ncol - 1 and vmax is not None:
                ax.text(1.04, 0.5, f"max {vmax:.2g}", transform=ax.transAxes, rotation=90,
                        va="center", fontsize=8, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLORS[k]) for k in TYPE_LABEL]
    fig.legend(handles, list(TYPE_LABEL.values()), loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    out.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:{INK};margin:24px;max-width:1500px}}
p{{color:{INK2};font-size:13px;line-height:1.45}} img{{max-width:100%}}</style></head><body>
<h2 style="font-weight:600;font-size:17px">{title}</h2><img alt="{title}" src="data:image/png;base64,{b64}"/>
<p>{note}</p></body></html>""")


# ----------------------------------------------------------------- per figure
def _viz(study):
    d = STUDIES / study / "viz"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_summary(study, tag, summary):
    p = STUDIES / study / "results" / f"summary_{tag}.json"
    p.write_text(json.dumps(summary, indent=1))
    return summary


def envelope_check(runs, ode, keys, days, factor=2.0):
    """Per observable and checkpoint day: replica [min, max] (replicas still running at
    that day), ODE value, and whether the ODE lies inside the range widened by `factor`."""
    out = {}
    for name, key in keys:
        rows = []
        for d in days:
            vals = []
            for r in runs:
                t = np.asarray(r["series"]["t_days"])
                if t[-1] + 1e-9 < d:
                    continue
                vals.append(float(np.asarray(r["series"][key])[int(np.argmin(abs(t - d)))]))
            to = np.asarray(ode["t_days"])
            ov = float(np.asarray(ode[key])[int(np.argmin(abs(to - d)))])
            if not vals:
                rows.append({"day": d, "n": 0, "ode": ov}); continue
            lo, hi = min(vals), max(vals)
            inside = (lo / factor) <= ov <= (hi * factor) if hi > 0 else ov < 1
            rows.append({"day": d, "n": len(vals), "min": lo, "median": float(np.median(vals)), "max": hi,
                         "ode": ov, "ode_within_x2": bool(inside)})
        out[name] = rows
    return out


def fig3():
    study, tag = "sego-fig3-small-patch", "p175_f0.05"
    runs, ode = load_runs(study, tag), load_ode(study, tag)
    s = summarize(runs, ode, 1225)
    t_end = [float(r["series"]["t_days"][-1]) for r in runs]
    s["lethal_by_day4_fraction"] = float(np.mean([r["lethal"] and te <= 4.0 for r, te in zip(s["replicas"], t_end)]))
    s["t_lethal_days"] = sorted(te for r, te in zip(s["replicas"], t_end) if r["lethal"])
    s["envelope"] = envelope_check(runs, ode, PANELS, [0.5, 1.0, 1.5, 2.0])
    s["envelope_pass"] = {k: all(r.get("ode_within_x2", True) for r in v) for k, v in s["envelope"].items()}
    _write_summary(study, tag, s)
    timeseries_html([("5% initial infection", runs, ode)], PANELS,
                    f"Fig 3B: {len(runs)} replicas (1225-cell patch, 5% initial infection) vs the ODE model",
                    "Blue: spatial model replicas (one line each). Black: the source's ODE-only reference at patch scale. "
                    "Immune populations are local + nearby (as the ODE sees them); signals are field totals.",
                    _viz(study) / "fig3b-timeseries.html", max_days=4)
    snap = next((r for r in runs if r["snapshots"]), None)
    if snap:
        snapshot_html(snap["snapshots"], ["epithelial", "immune"],
                      f"Fig 3A: one replica (seed {snap['meta']['seed']}) -- epithelial and local immune layers",
                      "Paper colours: uninfected blue, infected red, dead black; macrophage maroon, NK light blue, "
                      "CD8+ T light green (immune layer: black = empty).", _viz(study) / "fig3a-spatial.html",
                      {"epithelial": "Epithelial", "immune": "Local immune"})
    return s


def fig4():
    study, tag = "sego-fig4-lethal-exposure", "p500_v10"
    runs, ode = load_runs(study, tag), load_ode(study, tag)
    s = _write_summary(study, tag, summarize(runs, ode, 10000))
    timeseries_html([("Initial viral load 10x (ODE-lethal)", runs, ode)],
                    [("Uninfected cells", "H"), ("Extracellular virus", "V"), ("CD8+ T cells", "E")],
                    f"Fig 4B: {len(runs)} replicas (1 mm patch) at the ODE-lethal initial viral load vs the ODE model",
                    "Blue: spatial replicas; black: ODE reference.", _viz(study) / "fig4b-timeseries.html", max_days=15)
    snap = next((r for r in runs if r["snapshots"]), None)
    if snap:
        snapshot_html(snap["snapshots"], ["epithelial", "immune", "field_virus_z0"],
                      f"Fig 4A: replica {snap['meta']['seed']} -- epithelial, immune, extracellular virus",
                      "Virus scaled 0 to its maximum over the frames (printed at right).",
                      _viz(study) / "fig4a-spatial.html",
                      {"epithelial": "Epithelial", "immune": "Immune", "field_virus_z0": "Virus"})
    return s


def fig5():
    study = "sego-fig5-viral-load-sweep"
    cols, summ = [], {}
    for m in (1, 10, 100, 1000, 10000):
        tag = f"p500_v{m}"
        runs, ode = load_runs(study, tag), load_ode(study, tag)
        if not runs and not ode:
            continue
        cols.append((f"{m}", runs, ode))
        summ[str(m)] = _write_summary(study, tag, summarize(runs, ode, 10000))
    timeseries_html(cols, [("Uninfected cells", "H"), ("Infected cells", "I"),
                           ("Extracellular virus", "V"), ("Antibodies", "A")],
                    "Fig 5: initial viral load multipliers (1 mm patch) vs the ODE model",
                    "Columns: initial viral load multiplier m (source v0_ODE = 50 m). Blue: spatial replicas; black: ODE.",
                    _viz(study) / "fig5-timeseries.html", max_days=15)
    (STUDIES / study / "results" / "summary_all.json").write_text(json.dumps(
        {m: {k: v for k, v in s.items() if k != "replicas"} for m, s in summ.items()}, indent=1))
    return summ


def fig7():
    study = "sego-fig7-infection-fraction-sweep"
    cols, summ = [], {}
    for f in (0.001, 0.005, 0.01, 0.05):
        tag = f"p500_f{f:g}"
        runs, ode = load_runs(study, tag), load_ode(study, tag)
        if not runs and not ode:
            continue
        cols.append((f"{f:g}", runs, ode))
        summ[f"{f:g}"] = _write_summary(study, tag, summarize(runs, ode, 10000))
    timeseries_html(cols, [("Uninfected cells", "H"), ("Infected cells", "I"),
                           ("Extracellular virus", "V"), ("Antibodies", "A")],
                    "Fig 7: initial infection fractions (1 mm patch) vs the ODE model",
                    "Columns: initial infection fraction. Blue: spatial replicas; black: ODE.",
                    _viz(study) / "fig7-timeseries.html", max_days=15)
    (STUDIES / study / "results" / "summary_all.json").write_text(json.dumps(
        {m: {k: v for k, v in s.items() if k != "replicas"} for m, s in summ.items()}, indent=1))
    return summ


def fig6():
    study, tag = "sego-fig6-field-dynamics", "p500_v1000"
    runs = load_runs(study, tag)
    snap = next((r for r in runs if r["snapshots"]), None)
    if not snap:
        return None
    snapshot_html(snap["snapshots"], ["epithelial", "immune", "field_virus_z0", "field_ifn_z0",
                                      "field_chemokine_z0", "field_il10_z0"],
                  f"Fig 6: initial viral load 1000x, replica {snap['meta']['seed']} -- cells and fields over two weeks",
                  "Fields scaled 0 to each field's maximum over the frames (printed at right), as in the paper.",
                  _viz(study) / "fig6-spatial.html",
                  {"epithelial": "Epithelial", "immune": "Immune", "field_virus_z0": "Virus",
                   "field_ifn_z0": "Type I IFN", "field_chemokine_z0": "Chemokines", "field_il10_z0": "IL-10"})
    s = _write_summary(study, tag, summarize(runs, None, 10000))
    return s


def fig2():
    """Fig 2B: a 100 um (50-site) window of the immune layer, one frame per hour over
    5 hours; cell outlines from the stored ids, CD8+ T cell tracks, and the infected
    cells underneath that died between frames (x)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    study, tag = "sego-fig2-local-immune-detail", "p175_f0.05"
    runs = load_runs(study, tag)
    snap = next((r for r in runs if r["snapshots"] and "immune_ids" in r["snapshots"][0]), None)
    if not snap:
        return None
    frames = snap["snapshots"]
    w = 50
    imm = np.stack([f["immune"] for f in frames])
    cd8 = (imm == 6).sum(axis=0).astype(float)
    k = np.ones(w)
    dens = np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), 0, cd8)
    dens = np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), 1, dens)
    x0, y0 = (int(v) for v in np.unravel_index(int(dens.argmax()), dens.shape))
    win = lambda a: a[x0:x0 + w, y0:y0 + w]
    # CD8 tracks (centroids of each CD8 id seen in the window, per frame)
    tracks: dict = {}
    for i, f in enumerate(frames):
        ids, typ = win(f["immune_ids"]), win(f["immune"])
        for cid in np.unique(ids[typ == 6]):
            xs, ys = np.nonzero(ids == cid)
            tracks.setdefault(int(cid), []).append((i, xs.mean(), ys.mean()))
    kills = []          # one entry per epithelial CELL (5x5 tile), at its centre in window coords
    for i in range(1, len(frames)):
        a, b = win(frames[i - 1]["epithelial"]), win(frames[i]["epithelial"])
        px = np.argwhere((a == 2) & (b == 3))
        tiles = {((x0 + x) // 5, (y0 + y) // 5) for x, y in px}
        kills.append([(tx * 5 + 2 - x0, ty * 5 + 2 - y0) for tx, ty in sorted(tiles)])
    fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 3.2), squeeze=False)
    for i, f in enumerate(frames):
        ax = axes[0][i]
        ids = win(f["immune_ids"])
        ax.imshow(_type_rgb(win(f["immune"])), interpolation="nearest")
        edge = np.zeros_like(ids, dtype=bool)
        edge[:-1, :] |= ids[:-1, :] != ids[1:, :]
        edge[:, :-1] |= ids[:, :-1] != ids[:, 1:]
        edge &= ids > 0
        ex, ey = np.nonzero(edge.T[::-1])
        ax.scatter(ey, ex, s=0.25, c="#000000", marker="s", linewidths=0, alpha=0.6)
        for cid, pts in tracks.items():
            seg = [(xx, yy) for (j, xx, yy) in pts if j <= i]
            if len(seg) >= 1:
                px = [p[0] for p in seg]; py = [p[1] for p in seg]
                ax.plot(px, [w - 1 - v for v in py], color="#191919", lw=1.0)
                ax.plot(px[-1], w - 1 - py[-1], "o", ms=3, color="#191919")
        if i >= 1:
            for (kx, ky) in kills[i - 1]:
                if 0 <= kx < w and 0 <= ky < w:
                    ax.plot(kx, w - 1 - ky, "x", ms=6, color="#ffffff", mew=1.8)
        ax.set_title(f"{i} hr", fontsize=10, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLORS[t]) for t in (4, 5, 6)]
    fig.legend(handles, ["Macrophage", "NK cell", "CD8+ T cell"], loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120); plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    n_tracks = len([t for t in tracks.values() if len(t) >= 2])
    disp = [float(np.hypot(t[-1][1] - t[0][1], t[-1][2] - t[0][2])) * 2.0 for t in tracks.values() if len(t) >= 2]
    stats = {"window_origin_sites": [x0, y0], "frames": len(frames), "t0_days": float(frames[0]["t_days"]),
             "cd8_cells_tracked": n_tracks, "cd8_displacement_um_median": float(np.median(disp)) if disp else None,
             "infected_cells_died_in_window": int(sum(len(k) for k in kills))}
    title = f"Fig 2B: local immune cells in a 100 um window, hourly from day {frames[0]['t_days']:.2f} (replica {snap['meta']['seed']})"
    note = (f"Window origin x={x0}, y={y0} sites (2 um/site). Black outlines: cell boundaries; dark lines: CD8+ T cell tracks "
            f"(dot = current position); white x: an infected epithelial cell beneath the window that died since the previous frame. "
            f"{n_tracks} CD8+ T cells tracked, median displacement {stats['cd8_displacement_um_median'] or 0:.0f} um; "
            f"{stats['infected_cells_died_in_window']} infected cells died beneath the window.")
    (_viz(study) / "fig2b-immune-detail.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:{INK};margin:24px;max-width:1500px}}
p{{color:{INK2};font-size:13px;line-height:1.45}} img{{max-width:100%}}</style></head><body>
<h2 style="font-weight:600;font-size:17px">{title}</h2><img alt="{title}" src="data:image/png;base64,{b64}"/><p>{note}</p></body></html>""")
    (STUDIES / study / "results" / "summary_fig2.json").write_text(json.dumps(stats, indent=1))
    return stats


# Fig 1: every object and arrow of the schematic -> where it lives (programmatic check)
FIG1_OBJECTS = [
    # (symbol, name, where: spatial|ode, kind)
    ("H", "uninfected epithelial cell", "spatial", "cell type"), ("I", "infected epithelial cell", "spatial", "cell type"),
    ("D", "dead epithelial cell", "spatial", "cell type"), ("M", "macrophage", "spatial", "cell type"),
    ("K", "NK cell", "spatial", "cell type"), ("E", "CD8+ T cell", "spatial", "cell type"),
    ("V", "virus", "spatial", "field"), ("F", "type I IFN", "spatial", "field"),
    ("C", "chemokines", "spatial", "field"), ("L", "IL-10", "spatial", "field"),
    ("NB", "blood neutrophils", "ode", "state"), ("N", "tissue neutrophils", "ode", "state"),
    ("X", "ROS", "ode", "state"), ("T", "TNF", "ode", "state"), ("Sigma1", "signal Sigma1", "ode", "rule"),
    ("Sigma2", "signal Sigma2", "ode", "rule"), ("A", "antibodies", "ode", "state"), ("B", "B cells", "ode", "state"),
    ("P", "APCs", "ode", "state"), ("O", "CD4+ T cells", "ode", "state"), ("W", "IL-12", "ode", "state"),
    ("G", "type II IFN", "ode", "state")]

FIG1_ARROWS = [
    # (from, to, process, where, needle(s) that must appear in the implementing text)
    ("V", "H->I", "infection regulated by virus", "rules", ["from: H, to: I", "field['virus']"]),
    ("H", "D", "cellularized Allee death", "rules", ["type: allee"]),
    ("D", "H", "cellularized Allee recovery", "rules", ["type: recovery"]),
    ("I", "D", "infected apoptosis (resistance-gated)", "rules", ["ode['mu_i']"]),
    ("K", "I->D", "NK contact + nearby killing", "rules", ["shared_surface['NK']", "env['NK_nearby']"]),
    ("E", "I->D", "CD8+ contact + nearby killing", "rules", ["shared_surface['CD8']", "env['CD8_nearby']"]),
    ("X", "H->D, I->D", "ROS-induced death", "rules", ["ode['g_hx']", "ode['g_ix']"]),
    ("I", "V", "virus release", "fields", ["ode['g_vi']"]),
    ("H", "V", "virus uptake by uninfected cells", "fields", ["ode['g_vh']"]),
    ("A", "V", "antibody clearance of virus", "fields", ["ode['g_va'] * ode['A']"]),
    ("I", "F", "type I IFN release", "fields", ["ode['b_fi']"]),
    ("F", "V (via resistance)", "resistance gates virus release", "fields/rules", ["(1 - scalar['resist'])", "ode['a_rf']"]),
    ("P", "F", "APC-driven IFN", "fields", ["ode['P'] * ode['b_fp']"]),
    ("M", "C", "macrophage chemokine release", "fields", ["ode['b_c']"]),
    ("M", "L", "macrophage IL-10 release", "fields", ["ode['b_l']"]),
    ("L", "C, L", "IL-10 inhibits macrophage release", "fields", ["ode['g_1'] * field['il10']"]),
    ("Sigma1", "C, L", "TNF / dead-cell signal drives release", "fields", ["ode['Sigma1']"]),
    ("V", "M (chemotaxis)", "macrophages climb the virus gradient", "fields", ["{type: M, strength: 5000"]),
    ("C", "K, E (chemotaxis)", "NK / CD8+ climb the chemokine gradient", "fields", ["{type: NK, strength: 5000", "{type: CD8, strength: 10000"]),
    ("C", "M, K (recruitment)", "chemokine-driven recruitment", "immune", ["hilln(ode['C'], ode['a_mc']", "hilln(ode['C'], ode['a_kc']"]),
    ("P", "E (recruitment)", "APC-driven CD8+ recruitment", "immune", ["hilln(ode['P'], ode['a_ep']"]),
    ("D, V", "Sigma1, Sigma2", "spatial dead count and virus feed the ODE signals", "ode", ["D := tot_cell-H-I", "Sigma2 := Sigma1+(a_21*V)"]),
    ("M, Sigma2, L", "T", "TNF production", "ode", ["-> T;"]),
    ("T, L, C", "NB, N", "neutrophil recruitment", "ode", ["-> NB;", "-> N;"]),
    ("N", "X", "ROS from neutrophils", "ode", ["-> X;"]),
    ("V, DI, G", "P", "APC activation", "ode", ["-> P;"]),
    ("P, O", "W, G", "IL-12 and type II IFN", "ode", ["-> W;", "-> G;"]),
    ("P", "O", "CD4+ T activation", "ode", ["-> O;"]),
    ("W, P", "B", "B cell activation", "ode", ["-> B;"]),
    ("B, V", "A", "antibody production / consumption", "ode", ["-> A;"]),
]


def fig1():
    study = "sego-fig1-model-structure"
    bp_text = (WS / "workspace" / "blueprints" / "influenza_sego2022_faithful.yaml").read_text()
    from viva_multicell_blueprint.mechanism.ode_models import price2015 as P
    ode_text = P.spatial_model(1225, v_ini=0.0)
    import yaml
    from viva_multicell_blueprint.compile import compile as C
    from viva_multicell_blueprint.slab_run import load_with_overlay
    bp = load_with_overlay(WS / "workspace" / "blueprints" / "influenza_sego2022_faithful.yaml")
    doc = C(bp, "cpm")["state"]
    nodes = {k: v.get("address") for k, v in doc.items() if isinstance(v, dict) and "address" in v}
    doc_bp = yaml.safe_load(bp_text)
    cell_types = {c["name"] for c in doc_bp["cell_types"]}
    fields = {f["name"] for f in doc_bp["fields"]}
    spatial_map = {"H": "H", "I": "I", "D": "D", "M": "M", "K": "NK", "E": "CD8",
                   "V": "virus", "F": "ifn", "C": "chemokine", "L": "il10"}
    rows_o, rows_a, ok_all = [], [], True
    for sym, name, where, kind in FIG1_OBJECTS:
        if where == "spatial":
            tgt = spatial_map[sym]
            ok = tgt in (cell_types if kind == "cell type" else fields)
            loc = f"blueprint {kind} <code>{tgt}</code>"
            if sym in ("M", "K", "E"):
                ok = ok and f"cell_type: {tgt}" in bp_text
                loc += " + recruitment law (immune.types)"
        else:
            ok = (f"-> {sym};" in ode_text) or (f"{sym} :=" in ode_text)
            loc = "hybrid ODE " + ("assignment rule" if kind == "rule" else "integrated state")
        ok_all &= ok
        rows_o.append((sym, name, where, loc, ok))
    for src, dst, proc, where, needles in FIG1_ARROWS:
        text = ode_text if where == "ode" else bp_text
        ok = all(n in text for n in needles)
        ok_all &= ok
        rows_a.append((src, dst, proc, where, ", ".join(f"<code>{n}</code>" for n in needles), ok))
    expected_nodes = {"field": "local:SlabFieldProcess", "rules": "local:VectorRulesProcess",
                      "immune_ode": "local:HybridImmuneODEProcess", "cell_counts": "local:CellCountStep",
                      "halt_check": "local:HaltStep", "mechanics": "local:CPMSlabBackend"}
    nodes_ok = all(nodes.get(k) == v for k, v in expected_nodes.items())
    ok_all &= nodes_ok

    def tick(b):
        return "&#10003;" if b else "<b style='color:#c00'>missing</b>"
    trs_o = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{tick(e)}</td></tr>" for a, b, c, d, e in rows_o)
    trs_a = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td><td>{tick(f)}</td></tr>" for a, b, c, d, e, f in rows_a)
    trs_n = "".join(f"<tr><td><code>{k}</code></td><td><code>{v}</code></td><td>{tick(nodes.get(k) == v)}</td></tr>" for k, v in expected_nodes.items())
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Fig 1 model coverage</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:{INK};margin:24px;max-width:1200px}}
table{{border-collapse:collapse;margin:8px 0 22px;font-size:13px}} td,th{{border-bottom:1px solid #e6e6e6;padding:4px 10px;text-align:left;vertical-align:top}}
th{{color:{INK2};font-weight:600}} code{{font-size:12px}} p{{color:{INK2};font-size:13px}}</style></head><body>
<h2 style="font-weight:600;font-size:17px">Fig 1: every object and process of the model schematic, located in the faithful blueprint</h2>
<p>Objects inside the paper's dashed "spatial domain" are explicit cell types or diffusive fields in the blueprint; the rest are
states or rules of the authors' hybrid ODE (FluODE_20vars, vendored verbatim). Arrows are checked by the presence of the implementing
term. Overall: <b>{'all present' if ok_all else 'GAPS FOUND'}</b>.</p>
<h3 style="font-size:15px">Objects ({sum(r[4] for r in rows_o)}/{len(rows_o)})</h3>
<table><tr><th>Symbol</th><th>Object</th><th>Domain</th><th>Implemented as</th><th></th></tr>{trs_o}</table>
<h3 style="font-size:15px">Processes ({sum(r[5] for r in rows_a)}/{len(rows_a)})</h3>
<table><tr><th>From</th><th>To</th><th>Process</th><th>Where</th><th>Implementing term</th><th></th></tr>{trs_a}</table>
<h3 style="font-size:15px">Compiled composite (backend cpm)</h3>
<table><tr><th>Node</th><th>Address</th><th></th></tr>{trs_n}</table></body></html>"""
    _viz(study).joinpath("fig1-model-coverage.html").write_text(html)
    out = {"objects_present": sum(r[4] for r in rows_o), "objects_total": len(rows_o),
           "processes_present": sum(r[5] for r in rows_a), "processes_total": len(rows_a),
           "composite_nodes_ok": nodes_ok, "all_present": ok_all, "composite_nodes": nodes}
    (STUDIES / study / "results").mkdir(parents=True, exist_ok=True)
    (STUDIES / study / "results" / "coverage.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig3"]:
        res = globals()[name]()
        print(name, "done", json.dumps({k: v for k, v in (res or {}).items() if k != "replicas"}, default=str)[:600])
