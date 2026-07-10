# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The Integrated Methane Inversion (IMI) is an HPC/cloud workflow — not a library or service — that configures,
runs, and post-processes GEOS-Chem (atmospheric chemistry transport model) simulations to infer methane (CH4)
or CO2 emissions from TROPOMI/GOSAT/OCO2 satellite observations using a Bayesian analytical inversion. It's
driven end-to-end by a single YAML config file and orchestrated with bash, with Python doing the numerical/
scientific work. Runs happen on AWS EC2, or HPC clusters (Harvard Cannon, MIT Engaging, MSU Orion, NASA
Pleiades) via Slurm or PBS.

Full user docs: https://imi.readthedocs.io. This file only covers what's needed to navigate and modify the
codebase itself.

## Running the workflow

There is no build step and no conventional test suite — this is a pipeline invoked as a job:

```bash
sbatch run_imi.sh              # submits via Slurm, uses ./config.yml
sbatch run_imi.sh my_config.yml  # or an explicit config path
./run_imi.sh                   # can also run directly/interactively (e.g. inside tmux)
```

`run_imi.sh` sources `PythonEnv` (a conda/mamba env activation script referenced from the config) before
anything else, because parsing the YAML config itself requires Python. It then:
1. Parses `config.yml` into shell variables via `src/utilities/parse_yaml.py` (`eval $(python ... )`).
2. Validates required keys with `src/utilities/sanitize_input_yaml.py`.
3. Sources every `src/components/*/*.sh` file, then calls their `setup_*`/`run_*` functions based on boolean
   flags read from the config (`RunSetup`, `DoSpinup`, `DoJacobian`, `DoInversion`, `DoPosterior`, `KalmanMode`,
   `DoOSSE`, etc.).

`SafeMode: true` (default) aborts the run rather than overwriting an existing run directory under
`${OutputPath}/${RunName}` — respect this when testing; don't suggest `SafeMode: false` without flagging that
it allows silent overwrites.

To validate a config file's variables without running anything:
```bash
python src/utilities/sanitize_input_yaml.py config.yml
```

To regenerate the shell variable cross-reference (also done by CI on push to `dev`):
```bash
python src/utilities/generate_var_manifest.py
```
This rewrites `src/components/shell_variable_manifest.md`, which documents every shell variable, which
script(s) reference it, and where it's defined — the fastest way to trace a variable through the bash layer.

Python formatting is black (`.vscode/settings.json`); there is no configured linter/formatter CLI beyond that.

## Config-driven architecture

`config.yml` (documented inline and at `docs/source/user-guide/config-file.rst`) is the single source of
truth for a run. Every shell component and most Python scripts read their inputs from it (via the
parsed-into-env-vars mechanism above, or via `src/utilities/config_utils.py:load_config()` for Python code
that needs the raw YAML — e.g. for hierarchical CH4/CO2 species sections). Key sections: general run
identity (`RunName`, `Species`, date range), state vector settings, inversion hyperparameters (`PriorError`,
`ObsError`, `Gamma`, `LognormalErrors`, `OffDiagonalPriorCov`), the `Setup*`/`Do*` stage toggles, Kalman filter
settings, OSSE (synthetic-observation) settings, and cluster/path settings. When changing behavior that should
be user-configurable, add a key to `config.yml` (with a comment) and to the validation rules in
`sanitize_input_yaml.py`, rather than hardcoding.

Per-site config templates and environment/module-load files live under `envs/<Site>/` (e.g.
`envs/Harvard-Cannon/config.harvard-cannon.gcclassic.yml`, `*.env` files for compiler/module setup). When
adding support for a new cluster, mirror the pattern of an existing `envs/<Site>/` directory (a `config.*.yml`,
a `python.env`, and a `*.env` for the GEOS-Chem build/run environment).

## Pipeline stages (src/components/)

Each subdirectory under `src/components/` is one pipeline stage: a `<name>.sh` exposing `setup_*`/`run_*`
bash functions (sourced, not executed, by `run_imi.sh`), plus any Python helpers that stage needs. Stages run
roughly in this order for a standard (non-Kalman) inversion:

1. **setup_component** — `setup_imi`: downloads boundary conditions/restarts, resolves met-field/grid settings.
2. **template_component** — `setup_template`: builds the GEOS-Chem template run directory.
3. **statevector_component** — builds/reduces the emission state vector (`create_statevector`,
   `reduce_dimension`; clustering logic in `aggregation.py`).
4. **hemco_prior_emis_component** — runs HEMCO standalone to generate prior emissions.
5. **preview_component** — `run_preview`: estimates expected information content (DOFS) before committing to
   a full inversion (Python driver: `src/inversion_scripts/imi_preview.py`).
6. **spinup_component** — runs a GEOS-Chem spinup simulation to equilibrate initial conditions.
7. **jacobian_component** — `setup_jacobian`/`run_jacobian`: builds and submits the array of perturbation
   ("Jacobian") simulations, one or more state-vector elements per tracer (`NumJacobianTracers`).
8. **inversion_component** — `run_inversion`: runs the Bayesian analytical inversion
   (`src/inversion_scripts/run_inversion.sh` → `invert.py` or `lognormal_invert.py`) and result notebooks.
9. **posterior_component** — runs GEOS-Chem forward with posterior-scaled emissions to validate the inversion.

Two alternate top-level modes, mutually exclusive with the jacobian/inversion/posterior sequence above:
- **kalman_component**: `KalmanMode: true` runs a sequential Kalman filter over rolling time periods
  (`UpdateFreqDays`) instead of one static inversion — `run_kf` iterates `run_period` per period, threading
  posterior scale factors forward.
- **osse_component**: `EnableOSSE`/`DoOSSE` generate synthetic "true" observations from perturbed emissions
  (`make_random_sf.py`) to test the inversion's recovery skill, rather than using real satellite data.

`src/components/shell_variable_manifest.md` is auto-generated (see above) — don't hand-edit it.

## Python layer (src/)

- **`src/inversion_scripts/`** — the scientific core: `invert.py`/`lognormal_invert.py` (analytical Bayesian
  solve), `jacobian.py` (assembles the Jacobian matrix from perturbation runs), `imi_preview.py` (DOFS/
  information-content preview), `classify_TROPOMI_obs_to_CSgrids.py` (maps satellite obs onto model grid
  cells), `point_sources.py`/`plumes.py` (point-source and plume detection utilities), `postproc_diags.py`,
  `make_gridded_posterior.py`. `operators/` holds satellite observation operators
  (`satellite_operator.py`) used to map model state to simulated observations.
- **`src/utilities/`** — cross-cutting: config parsing/validation (`parse_yaml.py`, `config_utils.py`,
  `sanitize_input_yaml.py`, `override_config_variables.py`), data download (`download_TROPOMI.py`,
  `download_blended_TROPOMI.py`, `download_bc.py`, `download_gc_data.py`), state vector file creation
  (`make_state_vector_file.py`), and `common.sh` (shared bash functions: job submission across Slurm/PBS,
  `imi_failed` error trap, `print_stats`).
- **`src/geoschem_run_scripts/`** — templates (`run.template`, `gchp_ch4_run.template`) and array-job submit
  scripts for the actual GEOS-Chem/GCHP model executions launched by the jacobian/spinup/posterior stages.
- **`src/write_BCs/`** — a semi-standalone tool (own config, `config_boundary_conditions.yml`) for generating
  boundary condition files from a global GEOS-Chem run; not part of the main `run_imi.sh` pipeline.
- **`src/notebooks/`** — Jupyter notebooks for result visualization and Kalman-filter inspection, referenced
  from the docs' quick-start guide.

## Cross-cutting notes

- Bash and Python share state only through the config file and environment variables set by `parse_yaml.py`
  — Python scripts invoked from within component `.sh` files receive their inputs as CLI args or read
  `config.yml` themselves via `config_utils.load_config()`, not through a shared runtime object.
  `PYTHONPATH` is extended with the repo root in `run_imi.sh`, so Python modules use absolute imports rooted
  at `src.` (e.g. `from src.inversion_scripts.utils import ...`).
  `convert_sbatch_to_pbs` in `common.sh` does inline sed-based translation of `#SBATCH` directives to `#PBS`
  across component scripts when `SchedulerType: PBS` — check both scheduler code paths when editing job
  submission logic in a component's `.sh` file.
- Docs are Sphinx sources under `docs/source/`, built via Read the Docs (`.readthedocs.yaml`,
  `docs/requirements.txt`); update the relevant `.rst` alongside behavior changes that affect users
  (especially `docs/source/user-guide/config-file.rst` for new config keys).
