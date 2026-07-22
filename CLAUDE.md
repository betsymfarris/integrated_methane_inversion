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
