# Session handoff: Sego 2022 baseline investigation

Temporary notes for picking this work up in a new session (written 2026-12-09).
Not committed. Delete once read.

## Goal

Recreate the figures of Sego, Mochan, Ermentrout & Glazier 2022 (J Theor Biol
532:110918, influenza spatial model), with one study per figure (Figs 1–7; the
supplement has no figures). Use one paper-faithful blueprint compiled onto viva-cpm.
This is the baseline that later multi-backend investigations build on.

Ground truth is the paper plus the authors' CompuCell3D source. viva-cpm-studies'
influenza model is not faithful; use it only for its notes.

## Where everything is

**Workspace** (`viva-multicell-blueprint`, branch `tasnif_working`, pushed; latest commit
`38163cb`):

- Blueprint: `workspace/blueprints/influenza_sego2022_faithful.yaml`
- Investigation: `workspace/investigations/sego2022-baseline/investigation.yaml`. It
  contains:
  - the discrepancy log D1–D8 (choices where the paper and source differ)
  - open deviations O1–O2
  - engine notes
- Run plans, in `workspace/investigations/sego2022-baseline/plans/`:
  - `stage0_one_per_figure.json`: done
  - `stage1_reduced.json`: not run
  - `paper_scale.json`: 281 replicas, not run
- Cluster package, in `workspace/investigations/sego2022-baseline/hpc/`:
  - `sego2022_array.sbatch`: a SLURM job array, one replica per task. The lines marked
    `EDIT` need filling in.
  - `README.md`
- Studies: `workspace/studies/sego-fig{1..7}-*/` (schema v4). Each holds its
  `results/` (ODE references and summaries) and `viz/` (rendered figures).
- Scripts:
  - `scripts/sego2022_baseline.py`. Subcommands:
    - `ensemble`
    - `reference` (ODE-only reference)
    - `batch <plan> [--workers N | --index i | --count | --list]`
  - `scripts/sego2022_figures.py fig1 … fig7`: renders figures and writes summaries.
- Raw replica files go to `workspace/studies/sego-*/results/runs/<tag>/repNNN.npz`.
  They are git-ignored. Finished replicas are skipped on rerun.

**Simulator** (`viva-multicell-blueprint-sim`):

- Branch `tasnif_working` is pushed to vivarium-collective. Its head is `763f7dc`.
- The local clone is at `../viva-multicell-blueprint-sim`, installed editable in
  `.venv`.
- The workspace `pyproject.toml` and `uv.lock` pin this branch. Running `uv sync`
  locally would replace the editable clone with the git copy.
- The slab engine is selected by `mechanics_mapping.engine: slab`. Its files:
  - `compile/slab.py`
  - `backends/cpm_slab_backend.py`
  - `mechanism/{slab_fields,vector_rules,hybrid_immune,halt,vexpr}.py`
  - `mechanism/ode_models/price2015.py`
  - `slab_run.py`
  - Tests: `tests/test_slab_engine.py`, 11 tests, all passing.

**Workbench:** start it with `bash scripts/serve.sh`. The URL is in
`.pbg/server/server-info`. It needs viva-discovery-engine 0.3.1 in the venv.

**Source material:** the paper text and the CC3D source were unpacked into a
temporary scratchpad that won't survive.

- Re-download the source from
  https://ars.els-cdn.com/content/image/1-s2.0-S0022519321003374-mmc3.zip
  (sha256 6a17288df4dd1b1267d3272f3dc19c676b3c0dc06d52247a2b11894208f4760a).
- The user's uploaded PDFs are in `references/papers/`.

## Status by figure

| Study | Status |
|---|---|
| Fig 1, model structure | Done. The coverage check passes; verdict supported. |
| Fig 2, local immune detail | Ran. CD8+ T cells move less than the paper suggests (limitation noted). |
| Fig 3, 1225-cell patch, 5% infected | 9 of 50 replicas. 7/9 lethal at 3.1–4.2 d. 10 of 12 observables fall within the paper's envelope; uninfected and infected fail at day 2. |
| Fig 4, lethal ODE load ×10, 1 mm | 1 of 50. Non-lethal and cleared at day 3.0, as in the paper. |
| Fig 5, viral-load sweep | 1 of 20 per multiplier. The ordering matches the paper. ×1000 is milder (minimum 143 uninfected vs the paper's ≤10). |
| Fig 6, fields at ×1000 | Done (1 replica, as in the paper). Matches panel by panel; verdict supported. |
| Fig 7, infection-fraction sweep | 1 of 20 per fraction. Non-fatal at ≤1%; lethal at 5% at day 8.8, as in the paper. |

Open items:

- **O1:** in Fig 3, type I IFN runs 15–30% below the ODE, whereas the paper has it
  above.
- **O2:** Fig 5 at ×1000 is milder than the paper. This is based on one replica.
- **Fig 4A:** redraw it from an ensemble replica that forms a lesion. Seed 0 does not.

## Next steps

1. Get HPC access. Fill in the `EDIT` lines in `hpc/sego2022_array.sbatch`:
   - partition and account
   - environment activation; `uv sync` needs a Rust toolchain for viva-cpm
2. Submit the array:
   `sbatch --array=0-280%100 …`. Check the job count with
   `batch plans/paper_scale.json --count`.
   - Indices 0–230 are the 1 mm runs: about 3–5 h each on one core, 2 GB.
   - Indices 231–280 are Fig 3: about 5 min each.
3. Copy `results/runs/` back to the workspace. Then:
   - run `scripts/sego2022_figures.py fig3 fig4 fig5 fig6 fig7`
   - judge each study's claim and behaviour tests against the paper
   - diagnose O1 and O2 if they persist
4. Later, once the simulator branch is merged upstream, repin the simulator to a release
   tag. That means updating `pyproject.toml`, `uv.lock` and each study's
   `simulator.ref`.

## Lessons from this session

- A 1 mm replica takes hours. Eleven at once on the 12-core laptop took up to 7.8 h of
  wall-clock time. Full ensembles belong on the cluster.
- Background run launchers must use absolute paths. Watchers must also detect a crashed
  launch, not only count finished runs. A relative-path failure once went unnoticed for
  2 h.
- Run batches print a progress line every half simulated day. Set
  `SEGO_PROGRESS_MCS` to change the interval.
- Runs are deterministic per seed. Fig 6 is identical to Fig 5 ×1000 seed 0.
