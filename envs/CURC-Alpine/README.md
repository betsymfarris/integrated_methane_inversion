# README: Environment files for the CU Boulder Research Computing Alpine cluster

## Environment files for the IMI

`gcclassic.rocky+gnu12.minimal.env` loads the Spack-built GNU 12.2.0 toolchain (`compute_env2`
Spack environment) needed to compile and run GEOS-Chem Classic on Alpine. Source it directly, or
point `GEOSChemEnv` at it in your config file (the IMI sources it automatically).

```console
source gcclassic.rocky+gnu12.minimal.env
```

## Python environment for the IMI

`imi_env.yml` creates a Conda environment named `imi_env23`, kept separate from any `imi_env`
you may already have from a prior IMI version so this setup doesn't disturb it.

```console
conda env create --file imi_env.yml
conda activate imi_env23
```

`python.env` activates this environment (`module load anaconda; conda activate imi_env23`) and is
referenced via `PythonEnv` in `config.curc-alpine.gcclassic.yml`.

## Config file

`config.curc-alpine.gcclassic.yml` is a starting template for GCClassic runs on Alpine. Copy it to
`config.yml` at the repo root and edit `RunName`, dates, and region for your run:

```console
cp envs/CURC-Alpine/config.curc-alpine.gcclassic.yml config.yml
```

### Alpine-specific scheduler settings

Alpine requires an explicit `--qos` on every Slurm job submission (Harvard Cannon does not, since
it has cluster-wide defaults) and is renaming `amilan` -> `acpu` and `normal`/`long` ->
`cpu-normal`/`cpu-long` on 2026-08-05; the new names already work. The config template sets:

- `SchedulerPartition: "acpu"`
- `SchedulerQOS: "cpu-normal"` (use `"cpu-long"` for jobs needing more than the normal QOS's
  walltime limit)
- `SchedulerAccount: ""` — leave blank to use your default CURC allocation, or set it to charge
  a specific allocation (e.g. an Ascent allocation)

These are read by `run_imi.sh` and threaded through every `sbatch` call the IMI makes.

If you submit `run_imi.sh` itself via `sbatch run_imi.sh config.yml` (rather than running it
interactively), note its `#SBATCH` header is fixed at submission time and can't read `config.yml`
values — it currently requests `acpu`/`cpu-normal`/10 hours, sized for short runs. Edit that
header directly for longer pipelines.
