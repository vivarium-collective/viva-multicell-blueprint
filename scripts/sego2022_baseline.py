#!/usr/bin/env python3
"""Sego 2022 baseline investigation: run replica ensembles + the ODE reference.

Every simulation is the ONE faithful blueprint (workspace/blueprints/
influenza_sego2022_faithful.yaml) compiled through the simulator's single compile
path onto viva-cpm (`backend=cpm`, slab engine); a scenario overlay sets only the
paper's scenario axes (patch size, initial viral load or infected fraction, replica
seed) -- never the biology.

  ensemble   run N replicas of one scenario in parallel worker processes; each replica
             is written to <study>/results/runs/<tag>/rep<seed>.npz (time series; plus
             spatial snapshots for the replicas listed in --snapshot-reps)
  reference  the source's ODE-only reference (full 20-variable Price 2015 model at
             patch scale; the black lines of Figs 3B, 4B, 5, 7) -> <study>/results/ode_<tag>.json

Examples
  python scripts/sego2022_baseline.py ensemble --study sego-fig3-small-patch \\
      --patch 175 --frac 0.05 --replicas 50 --days 4 --workers 10 \\
      --snapshot-reps 0 --snapshot-days 0 0.25 0.5 1 1.5 2
  python scripts/sego2022_baseline.py reference --study sego-fig3-small-patch --patch 175 --frac 0.05 --days 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
BLUEPRINT = WS / "workspace" / "blueprints" / "influenza_sego2022_faithful.yaml"


def scenario_tag(patch: int, v0: float, frac: float) -> str:
    if v0 > 0:
        return f"p{patch}_v{int(v0 / 50) if v0 % 50 == 0 else v0}"
    return f"p{patch}_f{frac:g}"


def _one(args):
    (study, tag, patch, v0, frac, seed, days, snap_days, record_every, snap_ids) = args
    warnings.filterwarnings("ignore")
    from viva_multicell_blueprint.slab_run import run_slab, scenario_overlay
    out_dir = WS / "workspace" / "studies" / study / "results" / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"rep{seed:03d}.npz"
    if out.exists():
        return seed, "cached", 0.0
    ov = scenario_overlay(patch_sites=patch, v0_ode=(v0 if v0 > 0 else None),
                          infected_fraction=(None if v0 > 0 else frac), seed=seed)
    t0 = time.time()
    prog = int(os.environ.get("SEGO_PROGRESS_MCS", "720"))  # default: every half day
    label = f"[{study} {tag} rep{seed:03d}]"
    r = run_slab(BLUEPRINT, scenario=ov, max_days=days, record_every_mcs=record_every,
                 snapshot_days=snap_days, snapshot_layers=(0,), snapshot_ids=snap_ids,
                 progress_every_mcs=prog, progress=lambda m: print(label, m.strip(), flush=True))
    arrays = {f"s_{k}": np.asarray(v, dtype=np.float64) for k, v in r["series"].items()}
    for i, sn in enumerate(r["snapshots"]):
        for k, v in sn.items():
            if v is None:
                continue
            arrays[f"snap{i}_{k}"] = np.asarray(v)
    meta = {"seed": seed, "patch": patch, "v0_ode": v0, "frac": frac, "days": days,
            "stop": r["stop"], "final_mcs": r["final_mcs"], "wall_s": r["wall_s"],
            "n_epithelial": r["n_epithelial"], "n_snapshots": len(r["snapshots"]),
            "blueprint": str(BLUEPRINT.relative_to(WS))}
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, out)
    return seed, r["stop"], time.time() - t0


def cmd_ensemble(a):
    tag = a.tag or scenario_tag(a.patch, a.v0, a.frac)
    seeds = list(range(a.seed0, a.seed0 + a.replicas))
    jobs = [(a.study, tag, a.patch, a.v0, a.frac, s, a.days,
             tuple(a.snapshot_days) if s in set(a.snapshot_reps) else (), a.record_every, a.snapshot_ids)
            for s in seeds]
    print(f"[{a.study}] {tag}: {len(jobs)} replicas x {a.days} d on {a.workers} workers", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_one, j): j[5] for j in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                seed, stop, wall = f.result()
                print(f"  [{done}/{len(jobs)}] rep {seed}: stop={stop} wall={wall:.0f}s", flush=True)
            except Exception:
                print(f"  [{done}/{len(jobs)}] rep {futs[f]} FAILED", flush=True)
                traceback.print_exc()


def plan_jobs(plan_path) -> list[tuple]:
    """Expand a plan (JSON list of {study, patch, v0, frac, seeds: [..], days, snapshot_reps,
    snapshot_days, snapshot_ids}) into one job per replica, longest first. The order is
    deterministic, so a job's index is stable (used by cluster array jobs)."""
    plan = json.loads(Path(plan_path).read_text())
    jobs = []
    for e in plan:
        tag = e.get("tag") or scenario_tag(e["patch"], e.get("v0", 0.0), e.get("frac", 0.05))
        snap_reps = set(e.get("snapshot_reps", []))
        for sd in e["seeds"]:
            jobs.append((e["study"], tag, e["patch"], e.get("v0", 0.0), e.get("frac", 0.05), sd,
                         e.get("days", 14.0), tuple(e.get("snapshot_days", [])) if sd in snap_reps else (),
                         e.get("record_every", 30), bool(e.get("snapshot_ids", False))))
    jobs.sort(key=lambda j: -(j[2] ** 2 * j[6]))
    return jobs


def cmd_batch(a):
    """Run a plan through ONE worker pool, or (with --index) just one of its jobs:
    `--count` prints the number of jobs, `--list` prints index -> job."""
    jobs = plan_jobs(a.plan)
    if a.count:
        print(len(jobs))
        return
    if a.list:
        for i, j in enumerate(jobs):
            print(i, j[0], j[1], f"rep{j[5]:03d}", f"{j[6]}d")
        return
    if a.index is not None:
        j = jobs[a.index]
        print(f"job {a.index}/{len(jobs)}: {j[0]} {j[1]} rep {j[5]}", flush=True)
        seed, stop, wall = _one(j)
        print(f"done: stop={stop} wall={wall:.0f}s", flush=True)
        return
    print(f"batch: {len(jobs)} replicas on {a.workers} workers", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_one, j): j for j in jobs}
        for f in as_completed(futs):
            done += 1
            j = futs[f]
            try:
                seed, stop, wall = f.result()
                print(f"  [{done}/{len(jobs)}] {j[0]} {j[1]} rep {seed}: stop={stop} wall={wall:.0f}s", flush=True)
            except Exception:
                print(f"  [{done}/{len(jobs)}] {j[0]} {j[1]} rep {j[5]} FAILED", flush=True)
                traceback.print_exc()


def cmd_reference(a):
    warnings.filterwarnings("ignore")
    from viva_multicell_blueprint.mechanism.hybrid_immune import run_reference_ode
    n = (a.patch // 5) ** 2
    ref = run_reference_ode(num_epithelial=n, v0_ode=a.v0, frac_init_infected=a.frac,
                            days=a.days, record_every_mcs=a.record_every)
    tag = a.tag or scenario_tag(a.patch, a.v0, a.frac)
    out = WS / "workspace" / "studies" / a.study / "results" / f"ode_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"num_epithelial": n, "v0_ode": a.v0, "frac": a.frac,
                               "source": "ImmuneModelLib.immune_model_string_ode (FluODE_20varsODE), "
                                         "libRoadRunner CVODE", **ref}))
    print("wrote", out.relative_to(WS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ensemble", "reference"):
        q = sub.add_parser(name)
        q.add_argument("--study", required=True)
        q.add_argument("--patch", type=int, default=175)
        q.add_argument("--v0", type=float, default=0.0, help="source v0_ODE (= 50 x the paper's multiplier)")
        q.add_argument("--frac", type=float, default=0.05)
        q.add_argument("--days", type=float, default=14.0)
        q.add_argument("--tag", default=None)
        q.add_argument("--record-every", type=int, default=30)
        if name == "ensemble":
            q.add_argument("--replicas", type=int, default=1)
            q.add_argument("--seed0", type=int, default=0)
            q.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
            q.add_argument("--snapshot-reps", type=int, nargs="*", default=[0])
            q.add_argument("--snapshot-days", type=float, nargs="*", default=[])
            q.add_argument("--snapshot-ids", action="store_true", help="also store immune-layer cell ids")
    q = sub.add_parser("batch")
    q.add_argument("plan")
    q.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    q.add_argument("--index", type=int, default=None, help="run only job INDEX (cluster array task)")
    q.add_argument("--count", action="store_true", help="print the number of jobs and exit")
    q.add_argument("--list", action="store_true", help="print index -> job and exit")
    a = p.parse_args(argv)
    {"ensemble": cmd_ensemble, "reference": cmd_reference, "batch": cmd_batch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
