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

## CURC Alpine port (this branch: `curc-alpine-v2.3`)

This branch adds Alpine support alongside the existing sites. `envs/CURC-Alpine/` holds the
per-site files (`config.curc-alpine.gcclassic.yml`, `gcclassic.rocky+gnu12.minimal.env`,
`python.env`, `imi_env.yml`), following the same pattern as `envs/Harvard-Cannon/`.

- **Scheduler flags**: unlike Harvard Cannon, Alpine requires an explicit `--qos` on every
  `sbatch` call and has no cluster-wide default partition. Every `sbatch`/`submit_slurm_job` call
  site in the pipeline now appends `$SchedulerQOSFlag`/`$SchedulerAccountFlag` (built once in
  `run_imi.sh` from the config's `SchedulerQOS`/`SchedulerAccount` keys, empty string on other
  sites so this is a no-op elsewhere). `run_imi.sh`'s own `#SBATCH` header is hardcoded to
  `--partition=acpu --qos=cpu-normal` (can't read config.yml at submission time) — bump `--time`
  for longer pipelines.
- **`-c`/`--cpus-per-task` vs `--ntasks` (fixed after breaking a real run — don't reintroduce)**:
  a prior version of this port copied the old v2.2 CURC-Alpine patch's approach of blanket-changing
  every `-c $RequestedCPUs` to `--ntasks=$RequestedCPUs` across `common.sh`'s `submit_slurm_job`,
  `submit_jacobian_simulations_array.sh`, and `osse_sim.sh`. This is wrong for these jobs: they're
  all single-process, OpenMP-threaded GEOS-Chem/HEMCO runs (not MPI/multi-task), and
  `src/geoschem_run_scripts/run.template` does `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` with
  no fallback. `--ntasks=N` requests N separate 1-cpu task slots and never sets
  `$SLURM_CPUS_PER_TASK`; only `--cpus-per-task=N` does. Result: `OMP_NUM_THREADS` came out empty
  and every jacobian simulation failed immediately with `libgomp: Invalid value for environment
  variable OMP_NUM_THREADS` (exit code 159). Fix: request `--ntasks=1 --cpus-per-task=$RequestedCPUs`
  (or `$3`/`$InvCPU` as applicable) instead of `--ntasks=$RequestedCPUs` alone — same total core
  count, correct "shape" (one multi-threaded process, not N separate tasks). Verified empirically
  on Alpine: `srun --ntasks=4 ...` leaves `$SLURM_CPUS_PER_TASK` unset; `srun --ntasks=1
  --cpus-per-task=4 ...` sets it to `4`. GCHP code paths (`jacobian.sh`/`posterior.sh`/`spinup.sh`/
  `hemco_prior_emis.sh` GCHP branches, `submit_jacobian_simulations_array_gchp.sh`) are unaffected
  — those are genuinely multi-task MPI runs and already correctly use `-N $NUM_NODES -n
  $TOTAL_CORES -c 1`.
- **Conda env**: uses a separate env name `imi_env23` (not `imi_env`) so it doesn't collide with
  an existing v2.2 environment. Alpine's `conda` (classic solver, no libmamba/mamba available) is
  memory-starved even on a multi-core `sinteractive` session for this dependency set
  (cartopy/esmpy/xesmf/geoschem-gcpy) — clone from an already-solved env with
  `conda create -n imi_env23 --clone imi_env` and layer just the new v2.3 packages on top rather
  than solving the full env from scratch. Also: `pip install spherical-geometry` pulls in
  `astropy`, which silently upgrades `numpy` past 2.1 and breaks
  `numba -> sparse -> xesmf -> gcpy` — `imi_env.yml` now pins `numpy==1.26.4` again in the `pip:`
  section to prevent this.
- **Known upstream bug (not CURC-specific, fixed locally on this branch)**: `run_imi.sh`'s
  TROPOMI/blended auto-download call was missing the `$SchedulerPartition` argument that
  `submit_job`'s documented signature
  (`<SchedulerType> <output_bool> <Memory> <CPUs> <Time> <Partition> <Script> <AdditionalArguments>`,
  see `common.sh`) requires — every argument after `$RequestedTime` shifted left by one, so
  `$downloadScript` landed in the partition slot and `$StartDate` (e.g. `20250501`) landed in the
  script slot, and `sbatch` failed with `Unable to open file 20250501`. Confirmed present in the
  initial clone before any local changes, so this would hit any cluster whenever `DataPathObs` is
  unset. Fixed by adding `$SchedulerPartition` back in before `$downloadScript`. Worth reporting
  upstream to geoschem/integrated_methane_inversion, since the fix here is local-only.
- `src/write_BCs/run_boundary_conditions.sh` (the standalone custom-BC tool, not part of the main
  pipeline) still has an unpatched Harvard-specific `#SBATCH` header (`-p intermediate`, no
  `--qos`) — needs the same treatment if/when it's used on Alpine.
- **Config gap (fixed, was my mistake, not upstream)**: `config.curc-alpine.gcclassic.yml`
  initially omitted `CS_RES`/`STRETCH_GRID`/`STRETCH_FACTOR`/`TARGET_LAT`/`TARGET_LON`, reasoning
  they were GCHP-only since `sanitize_input_yaml.py` only requires them conditionally on
  `UseGCHP`. But `make_state_vector_file.py` reads `config['STRETCH_GRID']` unconditionally (no
  `.get()` guard) regardless of `UseGCHP` — every other site template (e.g. Harvard-Cannon)
  includes these keys even for GCClassic. Missing key crashed state-vector creation before
  `StateVector.nc` existed, which cascaded into a malformed `geoschem_config.yml` grid section
  (`grid%longitude%range has the wrong size`) and a SIGSEGV in GEOS-Chem's own error-stop path
  (GEOS-Chem Classic crashes instead of exiting cleanly on some config-parse errors) — one root
  cause, two-stage symptom. Fixed in the template and in the live `config_new.yml`.
- **Observed but not yet a confirmed problem**: after sourcing
  `gcclassic.rocky+gnu12.minimal.env`, `FLEX_HOME` and `MPI_HOME` are empty (Spack's
  `spack env activate` doesn't export `<pkg>_HOME` vars the way Lmod `module load` does, unlike
  what the env file's own comments assume). Didn't break the run so far since compilation
  succeeded, but worth checking if something needs Flex/MPI at runtime later.
- **`ncrename` missing breaks jacobian perturbation runs when `RestartFilePrefix` points at a BC
  file (fixed)**:
  our config (like the old v2.2 config) sets `RestartFilePrefix` to a
  `GEOSChem.BoundaryConditions.*` path rather than a genuine `GEOSChem.Restart.*` file, so its
  species variable is named `SpeciesBC_CH4`, not `SpeciesRst_CH4`. `jacobian.sh` (lines ~49-53)
  already has upstream logic to handle exactly this: `make_jacobian_icbc.py` writes a
  `GEOSChem.BoundaryConditions.lowbg.*` file when it detects `SpeciesBC_*`, then `jacobian.sh` `mv`s
  it to a `Restart.lowbg` filename and runs `ncrename -v SpeciesBC_CH4,SpeciesRst_CH4 ...` to fix
  the internal variable name. `ncrename` (part of NCO) is not on `PATH` in
  `gcclassic.rocky+gnu12.minimal.env` (not in `compute_env2`'s Spack view, not in `imi_env23`) —
  confirmed directly in `imi_output.log`: `jacobian.sh: line 53: ncrename: command not found`. The
  `mv` still runs, so the file is misnamed `Restart.lowbg.*` but still contains `SpeciesBC_CH4`
  inside — every perturbed jacobian run (0001+, but not the unperturbed base run 0000, which uses
  the real spinup restart) then fails with `HEMCO ERROR: Cannot find field SPC_CH4` (HEMCO's error
  message shows its own internal container name, not the netCDF variable it actually looked for).
  Fix: added `module load nco/4.8.1` to `gcclassic.rocky+gnu12.minimal.env` (loads standalone, no
  prerequisite compiler module needed; verified it doesn't alter `$CC`/`$FC`/`$NETCDF_HOME`).

## KalmanMode bugs found and fixed (2026-07-16)

Diagnosed from `imi_output.log` of a real `KalmanMode: true` run (`SCA_Blended_Normal_12km_Obspack_kalman_202408-202601_Weekly`,
one 7-day period, 2024-08-01 to 2024-08-08, GCClassic on CURC Alpine). **None of these are CURC-Alpine-specific
or triggered by too short a time range** — they're latent bugs in the generic `kalman_component`/notebook code
that would hit any cluster running `KalmanMode`, once the right calendar dates or code path are exercised. None
of the call sites for the crashing scripts are error-checked in `kalman.sh` (no `|| imi_failed`, just `python
...; wait`), so the pipeline kept running through all four failures instead of stopping — and several of the
surrounding `echo`/print statements are unconditional, so the log looks like things succeeded when they didn't.
Confirmed against the actual run directory: `archive_sf/` only had `prior_sf_period1.nc` (no
`posterior_sf_period1.nc`), and `ScaleFactors.nc`'s mtime matched the *prior* write, not the later inversion —
i.e. the real inversion output never got saved.

- **`get_run_duration` octal-parsing crash — fixed in `src/utilities/common.sh` (`get_run_duration`, ~line 469).**
  `date +%m`/`+%d` produce zero-padded values like `"08"`/`"09"`; bash arithmetic (`$((...))`) parses a
  leading-zero number as octal, and `8`/`9` aren't valid octal digits, so `$((m2 - m1))` aborts with `value too
  great for base (error token is "08")`. This isn't about total time range — it's about the literal digits 08/09
  appearing in any `StartDate`/`EndDate` month or day, which recurs every month (day 8, 9, 18, 19, 28, 29) and
  hit this run because the period was Aug 1–8. The aborted arithmetic makes `RunDuration_i` come back empty,
  which then silently shifts the argv list of the two `change_dates.py` calls in `run_period()`
  ([kalman.sh:124-126](src/components/kalman_component/kalman.sh#L124)) by one slot, causing
  `IndexError: list index out of range` at `change_dates.py:77` (missing `directory_to_edit`) both times —
  worth double-checking whether `geoschem_config.yml`'s dates actually got updated for affected runs, since the
  log's "Edited Start/End dates..." message is an unconditional `echo`, not a real success check.
  **Fix**: force base-10 interpretation with the `10#` prefix — `$((10#$m2 - 10#$m1))` etc. — for
  `years`/`months`/`days` in `get_run_duration`.
- **`multiply_posteriors.py: NameError: name 'config' is not defined` — fixed.** `multiply_posteriors.py`
  referenced `config['UseGCHP']` at line 33 but never loaded a config anywhere in the file — an unconditional
  crash on every Kalman period, on any cluster, regardless of dates. Called from
  [kalman.sh:155](src/components/kalman_component/kalman.sh#L155) right after `run_inversion`; the crash happens
  before the `sf.to_netcdf(...)` calls that write the updated `ScaleFactors.nc` and archive
  `archive_sf/posterior_sf_period{N}.nc` — **so the actual posterior scale factors from the inversion were never
  saved**, which is the main reason the run "kept going but produced no real output." **Fix**: added a
  `config_path` argument (loaded via `load_config`, same pattern as the other kalman_component scripts), and
  updated the `kalman.sh` call site to pass `$ConfigPath` as the first argument.
- **`print_posterior_emissions.py: NameError: name 'original_emis_ds' is not defined` — fixed.** In the non-GCHP
  branch (line 42), `areas = original_emis_ds["AREA"]` referenced a variable that's never assigned anywhere in
  the function — looks like a copy/paste from `prepare_sf.py` (which *does* define `original_emis_ds`) that
  dropped the assignment. The function already computes `hemco_diags = get_period_mean_emissions(...)` a few
  lines earlier (line 28) which contains the same `AREA` field (grid-cell area is time-invariant, so period vs.
  period-1 doesn't matter here) — this only breaks the "Total posterior emission" printout, not any saved
  output. **Fix**: `areas = hemco_diags["AREA"]` instead of `original_emis_ds["AREA"]`.
- **Visualization notebook `PermissionError` on `super_observations_GC.nc` — fixed in
  `src/notebooks/visualization_notebook.ipynb`.** The cell that exports super-observations to netCDF computes
  the correct, mode-aware output directory (`netcdf_path = f"{plot_save_path}/netCDF"`, where `plot_save_path`
  is `../output/period_{N}_plots` in Kalman mode vs. `./output` otherwise — see the cell that sets
  `plot_save_path`) and successfully `os.makedirs`'s it — but then wrote to a *different*, hardcoded path,
  `superobs_fpathout = './output/netCDF/super_observations_GC.nc'`, ignoring `plot_save_path` entirely. In
  Kalman mode (cwd = `kf_inversions/period{N}/`) that resolves to a directory that's never created. netCDF4/HDF5
  has a known quirk of reporting a missing parent directory as `PermissionError: [Errno 13] Permission denied`
  instead of `FileNotFoundError`, which is the actual traceback seen in the log — misleading, but the real issue
  is just "directory doesn't exist." This crash kills the entire `jupyter nbconvert --execute` call
  ([inversion.sh:120](src/components/inversion_component/inversion.sh#L120)), so **no HTML visualization report
  is produced for the period at all**, even though most of the plotting cells before it would have succeeded.
  **Fix**: `superobs_fpathout = f"{netcdf_path}/super_observations_GC.nc"`, reusing the already-correct,
  already-created `netcdf_path`.

## ObsPack diagnostic (`DoObsPack`) — stale sed + data staging (2026-07-17)

`DoObsPack: true` (config key, defaults `false` in every site template — see `envs/*/config.*.yml`) is
supposed to turn on GEOS-Chem's ObsPack diagnostic and point it at NOAA ObsPack data via
`activate_observations()` in [setup.sh:376-380](src/components/setup_component/setup.sh#L376). Investigated
after a user enabled it and it silently produced nothing. Three separate issues, only the first of which is a
code bug (now fixed); the other two are data-staging steps IMI doesn't do for you:

- **Not a dummy-tracer conflict.** `activate_observations` is only called for the *unperturbed* base jacobian
  run (`x -eq 0`) and the posterior run ([jacobian.sh:277-279](src/components/jacobian_component/jacobian.sh#L277),
  [posterior.sh:133](src/components/posterior_component/posterior.sh#L133)) — never for the perturbed
  multi-tracer jacobian runs that carry the dummy `CH4_000N` species. Confirmed `output_species: - CH4` (the
  real species) in an actual run's `geoschem_config.yml`. So Jacobian tracer-batching and ObsPack don't
  interact at all.
- **Fixed: stale `sed` pattern silently no-ops.** The `sed` that's supposed to rewrite `obspack.input_file`
  targeted `input_file: ./obspack_co2_1_OCO2MIP_2018-11-28.YYYYMMDD.nc` (an old GEOS-Chem CO2 template
  default), but the CH4 template this IMI version actually ships has
  `input_file: ./obspack_input_for_testing.20190701.nc`. Since the string never matched, `sed` succeeded
  with no error and did nothing — confirmed directly: a real run with `DoObsPack: true` had
  `activate: true` but `input_file` still the untouched placeholder, identical to a `DoObsPack: false` run's
  file. **Fix**: updated the `OLD=` string in `activate_observations()` to match the real default.
- **Not fixed by the sed alone — data must be staged manually.** `activate_observations` also does
  `ln -s ${DataPath}/Observations/ObsPack ObsPack`, and the (now-corrected) `input_file` points at
  `./ObsPack/CH4/<year>/obspack_ch4.YYYYMMDD.nc`. IMI does not download or generate this — the symlink target
  (`${DataPath}/Observations/ObsPack`) must already exist with **one netCDF file per day** (all sites
  combined; schema: `time`, `lat`/`lon`/`altitude`, 200-char `obspack_id`, `CT_sampling_strategy`) per the
  [GEOS-Chem ObsPack docs](https://geos-chem.readthedocs.io/en/stable/gcclassic-user-guide/obspack.html).
  The raw NOAA ObsPack GLOBALVIEWplus distribution (what `download_obspack`-style tools fetch, e.g. this
  user's `IMI_inputs/ch4/obspack_ch4_1_GLOBALVIEWplus_v8.1_*/data/nc`) is one file **per site/tower**, not
  per day, and the CH4 GLOBALVIEWplus product is specifically missing `CT_sampling_strategy` — it cannot be
  used as-is. It needs preprocessing via a community tool, either **`process_obspack`** (James East) or
  **`gcpy_campaigns`** (Jessica Haskins), neither of which lives in this repo. As of this writing that
  conversion hasn't been done yet for this user's downloaded data.

## Concurrent-read HDF5 file-locking failures on mass jacobian resubmission (2026-07-20)

Resuming a Kalman run mid-way (`FirstPeriod: 10` in `config_kalman.yml`) with all ~205 shared
`jacobian_runs/` directories resubmitted as one Slurm array produced ~150 failures, all
`HEMCO ERROR: Cannot find the <FIELD> field in file ...` (mostly `ALBEDO` from `GEOS_FP/.../A1/*.nc`
files, and `FRLAKE` from the single shared `GEOS_FP/2011/01/GEOSFP.20110101.CN.025x03125.NA.nc`
constants file every jacobian run opens). Initially suspected as corrupted `ExtData` — the user had
just deleted and manually re-downloaded a chunk of it (see the `download_gc_data.py` dry-run notes
elsewhere in this file) after that redownload session appeared to crash.

**Ruled out corruption, confirmed instead as concurrent-access contention.** Verified all ~194
recently-redownloaded files two ways: (1) `ncdump -h` schema comparison across every file within
each met-collection type (A1/A3cld/A3dyn/A3mstC/A3mstE/CN/I3) — zero outliers, and critically the
`ALBEDO`/`FRLAKE` variables *are* declared, by exactly the name HEMCO says it can't find; (2) a full
data read of every non-coordinate variable in every file via Python's `netCDF4` (not just the header)
— zero read errors across all 194 files. A file that's actually corrupted at the byte/chunk level
can't be read cleanly by a completely independent library, so this rules out data corruption.
What's left: ~205 Slurm array tasks all launched together, many reading the *same* shared met files
(especially that one CN constants file that literally every jacobian run opens) concurrently on GPFS,
immediately after those files were freshly written. This is a known trigger for spurious HDF5
file-locking failures on network/parallel filesystems — under heavy concurrent access HDF5 can fail
to read a variable that is genuinely present and intact.

**Fix**: added `export HDF5_USE_FILE_LOCKING=FALSE` to
`envs/CURC-Alpine/gcclassic.rocky+gnu12.minimal.env` (next to the other runtime exports). This env var
wasn't set anywhere in the repo before. With `ReDoJacobian: true`, resubmitting the same period after
this fix only re-executes the runs that actually failed (`run_jacobian_simulations.sh`'s
`is_valid_nc` check skips any run whose last-day output already has a full 24-timestep record) — no
need to delete/redownload `ExtData` or rebuild `jacobian_runs/`, and no need to restart the Kalman run
from scratch.

## `jacobian_runs/` storage accumulation in KalmanMode — `CleanUpJacobianRuns` flag (2026-07-22)

`jacobian_runs/` is **one shared set of ~205 run directories reused across every period** (`change_dates.py`
just rewrites dates in place each period — see the `KalmanMode bugs` section above). Nothing ever cleaned up
a period's raw diagnostic output (`GEOSChem.SpeciesConc.*.nc4`, `GEOSChem.StateMetLevEdge.*.nc4`) once that
period's inversion finished with it, so it accumulated **every period, forever**, in the same directories.
On a real run this hit ~190GB/period (perturbed runs are ~5x the base run's size since each bundles
`NumJacobianTracers` dummy-species perturbations per simulation) — 26 periods in, `jacobian_runs/` alone was
~4.9T out of the run's 5.0T total, and the user hit their full scratch quota at period 27.

**Confirmed via code tracing (not just file layout) that this data is genuinely single-use per period**:
`setup_gc_cache.py` reads the base run's raw output and writes a much smaller extracted copy to
`kf_inversions/period{N}/data_geoschem`; `satellite_operator.py`'s `virtual_satellite_columns_from_jacobian`
(~[operators/satellite_operator.py:1142](src/inversion_scripts/operators/satellite_operator.py#L1142)) reads
each perturbed run's raw `SpeciesConc` directly from `jacobian_runs/`, but only for that period's own
`gc_date`. Nothing downstream — later periods (which read only their own freshly-regenerated dates), 
`invert.py`, the visualization notebooks, or any user post-processing notebook — ever reads a period's raw
`jacobian_runs` output again once that period's `run_inversion.sh` has completed. What actually carries
forward between periods is the *scale-factor* state (`ScaleFactors.nc`, `archive_sf/*.nc`,
`hemco_prior_emis/OutputDir`), not retained concentration data — confirmed by checking `prepare_sf.py`
(the period-to-period nudging function), which touches only those files, never raw `SpeciesConc`.

**Fix**: new optional config key `CleanUpJacobianRuns` (bool, defaults `false` for backward compatibility —
see `optional_rules` in `sanitize_input_yaml.py`). When `true` (and only when `KalmanMode: true`),
`run_inversion.sh` deletes that period's raw `GEOSChem.SpeciesConc.*`/`GEOSChem.StateMetLevEdge.*` files
across all of `jacobian_runs/*/OutputDir/` as its very last step. This is safe by construction, not just by
intent: `run_inversion.sh` traps `ERR` and exits early on any failure (`send_error` at the top of the
script), so the cleanup block is only ever reached after `jacobian.py`, `invert.py`/`lognormal_invert.py`,
and `make_gridded_posterior.py` have all already succeeded for that period. Validated live on a real run
(periods 27 and 28): confirmed the `"Cleaning up raw jacobian_runs output..."` message and `DONE -- cleanup`
in each period's own `run_inversion_<jobid>.out` (note: this is a *separate* SLURM job from the main
`run_imi.sh` orchestrator — its output does **not** appear in `imi_output.log`), and confirmed on disk that
total run size dropped (179G → 146G) even as two more periods completed, versus growing ~190GB/period
before the fix.

**Practical notes**:
- Editing `run_inversion.sh` in a *live* run's own `${RunDirs}/inversion_template/run_inversion.sh` (not the
  `/projects` source) takes effect starting with the next period **without cancelling the running
  `run_imi.sh` job** — `run_period()` in `kalman.sh` `cp -r`'s this file fresh into each period's directory
  every time, and `run_inversion.sh` runs as its own freshly-submitted SLURM job that reads that copy off
  disk at submission time. This is different from `kalman.sh` itself: `run_imi.sh` sources it once at job
  start, so `run_period()`'s function body is frozen in memory for the life of that job — editing `kalman.sh`
  on disk has no effect on an already-running orchestrator.
- One-time recovery of already-accumulated space (not just the ongoing fix) used the same date-range-match
  logic manually: for each period with a confirmed `archive_sf/posterior_sf_period{N}.nc` (i.e. already
  complete), delete its dated files from every `jacobian_runs/*/OutputDir/`. Safe to run concurrently with a
  live job working on a *later* period, since a period never rereads another period's dated files.
- If a deleted period's raw jacobian output is ever needed again, it's fully deterministically
  reconstructible: `archive_sf/prior_sf_period{N}.nc` records the exact prior/scale-factor baseline that
  period was linearized around, and the meteorology is immutable archived GEOS-FP data — rerunning
  `change_dates.py` + the jacobian array job for that period's dates reproduces the same output, at the cost
  of the original compute time.

## `src/notebooks/kf_notebook.ipynb` ships with invalid JSON — fixed (2026-07-27)

`src/notebooks/kf_notebook.ipynb` (official v2.3 notebook, present since at least commit
`e6d1dea` "Add fixes for 12km simulations") fails to load in Jupyter/nbformat/any JSON parser
as shipped: `JSON Parse error: Expected ']'`. Root cause is a literal missing comma in one
cell's `source` array — the `open(...)` config-loading cell has
```json
"    open(\"...\"), Loader=yaml.FullLoader\n",
")"
"\n",
```
where the `")"` line needs a trailing comma before `"\n",`. Confirmed this is upstream, not
introduced by anything in this fork: the broken line is identical in the pristine repo source
and in every deployed copy checked (e.g. `kf_inversions/kf_notebook.ipynb` in a live run
directory) — the only difference between those copies is the `config` path itself (deploy-time
`sed`/copy logic correctly rewrites the path but doesn't touch or fix this unrelated syntax
bug). Note `grep -n '^    ")"$'` on this file matches 5 lines total; only this one (currently
line 55) is broken — the other 4 are legitimately the last line of their cell's `source` array
(correctly followed by `]`, no trailing comma needed) and must not be touched.
**Fix applied**: added the missing trailing comma, both in `src/notebooks/kf_notebook.ipynb`
(this repo) and in the already-deployed copy under the live `SCA_Blended_Normal_12km_...`
run's `kf_inversions/`. Worth reporting upstream, same as the other pre-existing v2.3 notebook
bugs already documented above (`visualization_notebook.ipynb`'s `super_observations_GC.nc`
path).

**Second, separate bug found in the same file** (`kalman.sh:20-22`'s deploy step, not the
notebook's own JSON): the placeholder config path gets replaced with `$ConfigPath`
(`${InversionPath}/${ConfigFile}` — the *live*, mutable config file in the repo root that was
used to launch `run_imi.sh`), not a path to this specific run's own archived
`${RunDirs}/config_${RunName}.yml`. Since `config_kalman.yml` (or whatever `ConfigFile` is)
keeps getting edited for later runs/periods (as this session did repeatedly — `FirstPeriod`,
`CleanUpJacobianRuns`, etc.), opening an older run's deployed `kf_notebook.ipynb` would load
whatever the repo-root config *currently* says, not what actually produced that run's results
— silently wrong for after-the-fact review. **Fix applied**: `kalman.sh`'s `sed` now
substitutes in `../config_${RunName}.yml` (relative, one level up from `kf_inversions/`,
pointing at the run's own stable archived config) instead of `$ConfigPath`. Only affects
future `run_imi.sh` invocations — `kalman.sh` is sourced once at job start, so this doesn't
retroactively fix already-deployed copies from a currently-running job (same
sourced-once-at-startup behavior noted elsewhere in this file).

**Third, separate bug in the same notebook**: the cell that builds `results_prefixes` (the
list of per-period result directories used for every downstream emissions/DOFS plot) assumes
*every* subdirectory of `kf_inversions/` matches the `period<N>` naming convention:
```python
results_prefixes = sorted(
    [f"./{name}/" for name in os.listdir(cwd) if os.path.isdir(os.path.join(cwd, name))],
    key=extract_number,
)
```
This breaks (`ValueError: invalid literal for int() with base 10: ''`) as soon as any other
directory exists alongside the `period{N}` ones — which happens on any real Kalman run once at
least one period has completed, because `visualization_notebook.ipynb` saves its own per-period
plots/HTML reports to `kf_inversions/output/period_N_plots/` (underscore-separated, a
completely different naming scheme — see the `plot_save_path` discussion earlier in this file).
Jupyter's own `.ipynb_checkpoints/` (created just from opening/editing this notebook) triggers
the identical failure. `extract_number()` itself is fine; the bug is the unfiltered directory
scan feeding it. **Fix applied**: filter to `re.fullmatch(r"period\d+", name)` before building
`results_prefixes`, in both `src/notebooks/kf_notebook.ipynb` and the live v3 run's deployed
copy.

**Fourth bug, same notebook — API signature drift**: `TypeError: get_posterior_emissions()
missing 1 required positional argument: 'species'`. `src/inversion_scripts/utils.py`'s
`get_posterior_emissions(prior, scale, species, OptimizeSoil=False)` requires `species`
positionally, but the notebook's only call site (cell computing `posteriors_ds`) only ever
passed `(priors_ds[i], scales[i])` — two args. `utils.py` was evidently updated (adding
`species`, likely for CO2/CH4 generality) without this notebook's call site being updated to
match. `species` was already defined earlier in the notebook (`species = config["Species"]`),
so the fix is just passing it through: `get_posterior_emissions(priors_ds[i], scales[i],
species)`. This one took noticeably long to actually error out — `priors_ds`/`scales` get
built first (one `get_period_mean_emissions`/`xr.load_dataset` call per period, i.e. real I/O
across all 74 periods) before the broken call is ever reached, so the failure surfaces well
after the cell starts running, not immediately.

## Which meteorology actually drives transport in a nested 0.125x0.15625 run (2026-08-03)

Investigated while building a site-level "footprint"/wind analysis (`src/notebooks/site_footprint_review.ipynb`,
`site_met_review.ipynb`) to confirm which archived wind data GEOS-Chem's own transport (advection)
actually reads, as opposed to what's easiest to find in `ExtData/`. Two candidate archives exist
on disk and it is not obvious from directory names alone which one the model uses:

- `ExtData/GEOS_0.25x0.3125_NA/GEOS_FP/` — the standard native-resolution GEOS-FP archive
  (`A1`, `A3dyn`, `A3cld`, `A3mstC`, `A3mstE`, `I3`, `CN` collections). `A1` is hourly and has
  `U10M`/`V10M` (10m diagnostic wind), but that is a *diagnosed near-surface* field, not the 3D
  dynamical wind used for advection.
- `ExtData/GEOS_0.125x0.15625_NA/GEOS_FP_DerivedWinds/` — a separate, purpose-built, native
  0.125x0.15625, hourly product (`A1dyn`: `UA`/`VA` at 72 levels; `I1dyn`: `PS`/`SPHU`). File
  metadata: title "GEOS FP (Forward Processing) Derived Wind Fields", built via
  https://github.com/LiamBindle/fv3_mass_flux_tools — i.e. a mass-flux-consistent wind product
  specifically constructed to support nested high-resolution transport.

**Confirmed: it's the second one.** The actual met config lives in `template_run/HEMCO_Config.rc`
(copied into every `jacobian_runs/*/`, `spinup_run/`, `posterior_run/`) — not
`hemco_prior_emis/HEMCO_Config.rc`, which is a separate, standalone config used only to
precompute prior emissions offline and has `METEOROLOGY: false`. The simulation's own copy has
`METEOROLOGY: true` (`template_run/HEMCO_Config.rc:52`) and includes
`HEMCO_Config.rc.gmao_metfields_0125` (`:1042-1044`), which defines `METDIR` = the standard
0.25-deg `GEOS_FP` archive and `HIGHRES` = `GEOS_FP_DerivedWinds`. Critically, the standard
archive's `A3dyn` block (`$METDIR`, lines ~100-103) supplies only `DTRAIN`/`OMEGA`/`RH` — **no
U or V at all** — while `State_Met%U`/`V` are read from the `$HIGHRES` block (`UA`/`VA` from
`A1dyn`, `PS`/`SPHU` from `I1dyn`, ~lines 122-129), hourly, at native 0.125x0.15625 resolution.
`src/components/template_component/template.sh` wires in this specific met-fields file
whenever `Res == "0.125x0.15625"`, so the `DerivedWinds` selection is deliberate and
resolution-triggered, not incidental. HEMCO reads the exact matching hourly snapshot each hour
(cycle flag `EFY` = exact/forced, no inter-file time-interpolation); whether GEOS-Chem's core
transport further sub-interpolates within that hour down to its own 150s dynamics timestep
(`transport_timestep_in_s: 150` in `geoschem_config.yml`) was not traced and is left open.

**Practical implication for site-level "zoom in" analyses**: `Met_U10M`/`Met_V10M` (what
`site_met_review.ipynb` currently reads from a run's `GEOSChem.StateMet.*.nc4` output) is a
reasonable proxy for "what a ground sensor would feel," but it is not the field the inversion's
own transport was actually built on. When moving from the current weekly-mean coarse pass to a
genuinely hourly, event-level comparison, pull `UA`/`VA` directly from
`ExtData/GEOS_0.125x0.15625_NA/GEOS_FP_DerivedWinds/YYYY/MM/DD/*.A1dyn.*.nc4` instead — that is
the actual data provided to the inversion, at the resolution the inversion actually ran at, not
a diagnostic proxy for it.

## `kf_notebook.ipynb`'s sector-composition plots: which "prior" they actually use (2026-08-06)

Investigated after questioning whether the regional per-sector posterior/prior ratio plot
(`kf_notebook.ipynb`'s "Sector composition over time" section) was silently comparing against a
Kalman-filter-nudged, rolling prior rather than the true original one. It is not — traced the
exact call chain and confirmed empirically. Two separate, unrelated "prior" concepts exist in
this run and it's easy to conflate them:

- **`archive_sf/prior_sf_period{N}.nc`** (`prepare_sf.py`) — a *cumulative, nudged* multiplier
  on period 1's original prior, generally not 1 for `N > 1`. This is what
  `landfill_plume_202508.ipynb`'s scale-factor-change map uses, and the *incremental*
  single-period correction there is `posterior_sf/prior_sf` (see that notebook's own intro for
  the full derivation).
- **`hemco_prior_emis/OutputDir`** (read via `get_period_mean_emissions`, `prior_cache_path` in
  `kf_notebook.ipynb`) — the true, un-nudged, original HEMCO emissions for each period's own
  real calendar dates, completely untouched by the Kalman filter. This is what feeds
  `sector_totals_df["prior_Tg"]` and therefore every sector-composition plot. Confirmed by
  direct calculation: Landfills' `prior_Tg` was bit-for-bit identical (0.25401 Tg/yr) at periods
  1 (Aug 2024), 30 (Feb 2025), 53 (Jul 2025), and 55 (Aug 2025); a genuinely seasonal sector
  (Wetlands) correctly varied a lot over the same periods (0.0027 / 0.0255 / 0.0031 Tg/yr),
  proving the flatness is a real property of the Landfills source data, not a frozen/stale
  read. `posterior_Tg = prior_Tg * posterior_sf_period{N}` (the cumulative absolute SF above),
  so `posterior_Tg/prior_Tg` in this notebook's plots is already expressed against the *true*
  original prior throughout — no fix was needed.

**Why Landfills specifically comes out flat in this ROI, despite EDGARv8 having genuine monthly
Landfills data**: `hemco_prior_emis/HEMCO_Config.rc` has two competing Landfills sources at the
same HEMCO category (5): `GHGI_LANDFILLS_IND/MSW/COMP` (masked to `CONUS_MASK`, hierarchy 100,
annual-only files) and `EDGAR8_CH4_SWD_LDF` (global, no mask, hierarchy 1, genuinely monthly
files, `.../1-12/1/0`). HEMCO uses the highest-hierarchy source wherever it has data within a
category; since GHGI's hierarchy (100) vastly outranks EDGAR's (1) and GHGI covers all of
CONUS, the annual GHGI product wins everywhere in this California ROI and EDGAR's monthly
variation never surfaces here (it would only show up somewhere outside GHGI's national
coverage). Not yet tested: deliberately raising EDGARv8's hierarchy above GHGI's for Landfills
specifically, to get monthly resolution in this ROI at the cost of losing the (presumably more
accurate) GHGI national inventory — a live idea, not yet acted on.

**Separately, not the same file**: the standalone concentration-prior run
(`gc_0125x015625_NA_47L_geosfp_CH4_imi_v3_prior`, used as `PRIOR_CONC_DIR`/`FIXED_PRIOR_DIR` for
concentration plots elsewhere) has its own bundled `HEMCO_diagnostics.202508010000.nc` — checked
it while looking for an independent cross-check of `hemco_prior_emis`, and found it's empty
(every sector, including Livestock, sums to exactly 0.0 Tg over the ROI). Not pursued further
since nothing in this notebook family actually reads that file (the standalone run is only ever
used for its `SpeciesConc` output), but worth knowing if anyone considers using it for anything
emissions-related in the future.

## Cross-cutting notes

- **`SafeMode` doesn't cover every stage.** `run_imi.sh`'s own `SafeMode` check only guards
  `spinup_run`/`jacobian_runs`/`inversion`/`posterior_run` under `${RunDirs}`. Separately,
  `hemco_prior_emis.sh`'s `run_hemco_prior_emis()` has its own hardcoded, unconditional check
  (`if [[ -d ${RunDirs}/hemco_prior_emis ]]; then ERROR exit 9999`, no `SafeMode` reference at
  all) — confirmed identical in the v2.2 codebase too, so this is long-standing upstream behavior,
  not new to v2.3 or the CURC-Alpine port. Practical effect: a leftover `hemco_prior_emis/`
  directory from an earlier failed/partial run blocks any rerun regardless of `SafeMode`, and must
  be deleted manually (`rm -rf ${RunDirs}/hemco_prior_emis`) before retrying with
  `DoHemcoPriorEmis: true`.
- **`template_run/` existence-only check can serve a stale `geoschem_config.yml`.**
  `hemco_prior_emis.sh`'s `run_hemco_prior_emis()` only creates `template_run/` (via
  `setup_template`, which fills in `geoschem_config.yml`'s `grid.longitude/latitude.range` from
  `StateVector.nc` via `calculate_geoschem_domain` in `template.sh`) if the directory doesn't
  already exist — `if [[ ! -d ${RunDirs}/template_run ]]`. It never checks whether an existing
  `template_run/` is actually valid. If an earlier run created `template_run/` before crashing
  (e.g. before `StateVector.nc` existed or was correct), every later retry silently reuses that
  stale, broken `geoschem_config.yml` (symptom: GEOS-Chem `QFYAML ERROR: Variable
  grid%longitude%range has the wrong size` and a SIGSEGV in the dry-run, even though the real
  `StateVector.nc` is fine by then) — check file mtimes (`geoschem_config.yml` vs `StateVector.nc`)
  to confirm. Fix: `rm -rf ${RunDirs}/template_run` (in addition to `${RunDirs}/hemco_prior_emis`)
  before retrying, so it gets rebuilt from the current state vector.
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
