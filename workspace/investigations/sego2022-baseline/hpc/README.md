# Running the Sego 2022 ensembles on a cluster

The full paper-scale replica set (`plans/paper_scale.json`, 281 replicas) is too heavy for a
workstation: a single 1 mm × 1 mm replica takes hours on one core. Each replica is independent,
so the plan runs as a SLURM job array, one replica per task (`hpc/sego2022_array.sbatch`).

| Study | Scenario | Replicas |
|---|---|---|
| sego-fig3-small-patch | 175×175, 5% infected, 4.5 d | 50 |
| sego-fig4-lethal-exposure | 1 mm, viral load ×10, 14 d | 50 |
| sego-fig5-viral-load-sweep | 1 mm, ×1 … ×10⁴, 14 d | 20 each |
| sego-fig6-field-dynamics | 1 mm, ×1000, 14 d (snapshots) | 1 |
| sego-fig7-infection-fraction-sweep | 1 mm, 0.1–5% infected, 14 d | 20 each |

Environment: `uv sync` in a checkout of this workspace's `tasnif_working` branch installs
everything, including the simulator (`viva-multicell-blueprint-sim`, branch `tasnif_working`,
pinned in `pyproject.toml`) and `viva-cpm` (a Rust build; needs a Rust toolchain on the build
node). Pin threads to 1 (the script does).

    python scripts/sego2022_baseline.py batch <plan> --count   # number of array tasks
    python scripts/sego2022_baseline.py batch <plan> --list    # index -> study / scenario / seed
    python scripts/sego2022_baseline.py batch <plan> --index 7 # run one replica

Finished replicas (`results/runs/<tag>/repNNN.npz`) are skipped, so resubmitting the array only
reruns what is missing. Copy the `results/runs/` folders back to the workspace and run
`python scripts/sego2022_figures.py fig3 fig4 fig5 fig6 fig7` to rebuild the figures and summaries.
