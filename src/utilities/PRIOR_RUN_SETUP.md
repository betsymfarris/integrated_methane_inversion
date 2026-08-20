# Setting up a standalone "prior" GEOS-Chem forward run for an IMI Kalman run

This documents how `gc_0125x015625_NA_47L_geosfp_CH4_imi_v3_prior/` was built and why, so it
can be redone (e.g. at a different resolution, or against a different IMI run) without
re-deriving all of this from scratch.

## What this is for

IMI's Kalman-filter mode never runs a genuine continuous forward simulation with the
*original, unscaled* prior emissions — every period's "base case" (`jacobian_runs/*_0000`)
is nudged toward the previous period's posterior (see "What NOT to use" below). If you want
prior emissions **and** prior concentrations for the whole run period, comparable against the
posterior, you need a separate, standalone GEOS-Chem run that reads the same prior emissions
IMI used but applies no scale factors and runs continuously start-to-finish.

## What NOT to use as a starting point (and why)

- **Don't hand-copy an old run at a different resolution and edit the resolution fields.**
  GEOS-Chem Classic's resolution isn't a single config value — it touches grid definition,
  HEMCO's met-field wiring (see the `HEMCO_Config.rc.gmao_metfields_0125` include below), and
  potentially the species database / config schema if the GEOS-Chem *version* differs too.
  Pairing an old run's leftover files with a different compiled binary risks silent version
  mismatches.
- **Don't just clone `jacobian_runs/{RunName}_0000` as-is.** It looks like "the unperturbed
  base case," but it is *not* a plain prior run:
  - `HEMCO_Config.rc` has `Emis_PosteriorSF: true`, which multiplies the prior emissions by
    `ScaleFactors.nc` — the same file that gets nudged toward last period's posterior every
    period. Every period's "prior" run is actually prior × nudge, not the static original prior.
  - `AnalyticalInversion: true` is also on, which activates the `SCALE_PERT` /
    `SCALE_ELEM_000N` state-vector-perturbation machinery (inert for `_0000` specifically, but
    still wired in — no reason to carry it into a standalone run).
  - Its `geoschem_config.yml` dates get rewritten to whatever period the Kalman filter is
    currently on, not the full run range.
  - Diagnostics are deliberately trimmed for the array-job context (restart-writing off,
    `HEMCO_Diagn.rc` emissions all commented out) to cut data volume across ~200 parallel
    array members. Fine for the pipeline, not what you want standalone.

## What TO use as a starting point

Clone `jacobian_runs/{RunName}_0000` anyway -- but fix the above explicitly, rather than
starting from an old/differently-versioned directory. Reasons:
- It's already built against the *exact* GEOS-Chem version/compile that produced the real
  Kalman results (same `CodeDir`, same `GEOSChem_build/gcclassic`) -- zero version-merge risk.
- It's already at the right resolution/domain, with real emissions/species config filled in
  (not just a bare template).
- Its restart (`Restarts/GEOSChem.Restart.20240801_0000z.nc4`) is a symlink straight to the
  run's actual `spinup_run/` output -- the correct, already-spun-up initial condition.

## Step by step

1. **Copy `jacobian_runs/{RunName}_0000`** to a new standalone directory. Use plain `cp -r`,
   **not** `cp -rL` -- `-L` dereferences symlinks into full copies, which turned a
   ~130KB directory into 2.6GB by duplicating the entire GCClassic source tree that `CodeDir`
   normally just points at.

2. **Fix the `gcclassic` executable symlink.** In its original location it's a *relative*
   link (`../../GEOSChem_build/gcclassic`) that only resolves correctly from inside
   `jacobian_runs/`. Once copied elsewhere, repoint it with an absolute path at the same
   shared binary:
   ```bash
   ln -sf /path/to/RunName/GEOSChem_build/gcclassic ./gcclassic
   ```

3. **In `HEMCO_Config.rc`, disable the two Kalman-specific switches**, leave the rest alone:
   ```
   --> AnalyticalInversion    :       false   # was true
   --> UseTotalPriorEmis      :       true    # leave as-is -- see caution below
   --> Emis_PosteriorSF       :       false   # was true
   ```

4. **Fix `CH4_Emis_Prior`'s data path.** ⚠️ **Do this with a short symlink, not a long
   absolute path** -- see the HEMCO line-length caution below. The safe pattern:
   ```bash
   ln -s /path/to/RunName/hemco_prior_emis/OutputDir ./prior_emis
   # then in HEMCO_Config.rc, point CH4_Emis_Prior at ./prior_emis/HEMCO_sa_diagnostics...
   ```

5. **Extend `geoschem_config.yml`'s `start_date`** back to the beginning of the run (it will
   have been rewritten to whatever period the Kalman filter last ran).

6. **Trim `Restarts/`** down to just the real initial-condition file for your start date
   (delete the other periodic ones -- they're BC-derived symlinks jacobian.sh re-links every
   period, not a real restart chain, and are irrelevant to a single continuous run).

7. **Clear stale `OutputDir/`** contents left over from the array-job context.

8. **Restore whatever diagnostics you actually want.** At minimum, re-enable the `Restart`
   collection in `HISTORY.rc` (checkpointing for a long single job) and uncomment the
   `EmisCH4_*` lines in `HEMCO_Diagn.rc` if you want the run to independently record its own
   applied emissions.

9. **Write a standalone SLURM job.** Source the site's GEOS-Chem environment file (same one
   the real IMI run uses, so you get identical compiler/netCDF/`HDF5_USE_FILE_LOCKING`
   settings), `cd "$SLURM_SUBMIT_DIR"` (**not** `cd "$(dirname "$0")"` -- see caution below),
   then `./gcclassic >> log`.

## Cautions and warnings (all hit for real while building this one)

- **HEMCO config lines have a hard 255-character limit.** `hco_config_mod.F90`'s base-emissions
  reader uses a fixed-length line buffer. Substituting a long absolute path for a data file
  broke this silently at HEMCO-init time (`Line is too long - cannot read line...`), which then
  cascaded into a `Config_ReadFile` error and a SIGSEGV during GEOS-Chem's own cleanup path
  (it doesn't always exit cleanly on a config-parse error). **Fix**: use a short symlink inside
  the run directory instead of embedding a long absolute path directly in `HEMCO_Config.rc`.
  Check any file you edit with `awk 'length($0) > 255 {print NR}' HEMCO_Config.rc` before
  submitting.

- **`cd "$(dirname "$0")"` does not work in an `sbatch` script.** Under Slurm, `$0` resolves to
  a copy of the script staged in `/var/spool/slurmd/job.../`, not the directory you actually
  ran `sbatch` from. Use `cd "$SLURM_SUBMIT_DIR"` instead. (This killed the first submission of
  a related job in this same session with `python: can't open file ...: No such file or
  directory`.)

- **`UseTotalPriorEmis: true` is correct, not a bug, even though it "skips global/regional
  inventories."** It correctly turns off GFED separately (avoiding double-counting fire
  emissions already folded into the combined prior total) and reads
  `EmisCH4_Total_ExclSoilAbs` rather than `EmisCH4_Total` -- soil absorption isn't missing,
  it's applied by a separate, always-on `MeMo_SOIL_ABSORPTION` HEMCO entry outside this switch
  entirely. Don't flip this to `false` or you'll silently switch to recomputing every raw
  emissions inventory from scratch instead of using IMI's actual prior.

- **Prior emissions are read via a live symlink into the IMI run's own directory
  (`hemco_prior_emis/OutputDir`), not copied.** If that IMI run directory is ever deleted or
  its `hemco_prior_emis/` regenerated, this standalone run (and any future rerun of it) breaks.
  It is *not* a self-contained copy.

- **`cp -r`, never `cp -rL`, when cloning a run directory.** `-L` dereferences every symlink
  (`CodeDir`, `runScriptSamples`, the `gcclassic` binary) into a full copy, ballooning a
  ~130KB directory into multiple GB by duplicating the shared GCClassic source/build tree.

- **`cpu-long` QOS requires a walltime strictly greater than 24 hours** -- requesting exactly
  `1-00:00:00` is rejected at submission (`Error: The requested runtime of the long QoS must
  be greater than 24 hour(s)`).

- **Runtime estimates here are extrapolated, not measured for the full run.** A single 7-day
  period of this exact run (the unperturbed base case, `_0000`) took ~15 minutes per `sacct`.
  Scaling linearly to 519 days gives ~18.5 hours; the job was budgeted at 48 hours for margin.
  A true continuous run could be somewhat faster (no repeated per-period job-dispatch/restart
  overhead) or slower (I/O accumulation) than that extrapolation -- treat it as a starting
  estimate, not a guarantee.

- **Meteorology (wind, PBL, etc.) is read from an external archive, independent of the
  species/CH4 restart.** This means a short, disposable GEOS-Chem run for inspecting
  atmospheric conditions over a specific window doesn't need to be "part of" a larger
  continuous run, or use a matching restart -- any valid restart works, since wind/PBL output
  doesn't depend on which one you pick. Only species *concentrations* require restart
  continuity.

- **Resolution mismatch when comparing against an older standalone run.** If comparing this
  0.125°x0.15625° run's output against an older run at a different resolution (e.g.
  0.25°x0.3125°), remember transport/grid differences alone will produce real differences in
  concentrations, independent of any emissions difference.
