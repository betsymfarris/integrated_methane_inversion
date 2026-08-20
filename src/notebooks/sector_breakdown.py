"""
Sector breakdown of prior CH4 emissions at a single lat/lon, averaged over a
date range, from a directory of HEMCO_sa_diagnostics.YYYYMMDD0000.nc files
(IMI's hemco_prior_emis/OutputDir convention -- one file per day).

Self-contained: only needs xarray/numpy/pandas, no IMI repo import -- so this
also works standalone (e.g. copied to a laptop pointed at a local backup of
a prior_emis directory, not just on the HPC alongside a full IMI checkout).

Usage: edit the CONFIG block below, then:
    python sector_breakdown.py
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

# =====================================================================
# CONFIG
# =====================================================================
PRIOR_CACHE_DIR = "/Users/bfarris/Library/CloudStorage/OneDrive-UCB-O365/IMI_backup/CA_lognorm_defaults/hemco_prior_emis/OutputDir"

# Matches "period 1" of the v3 run (2024-08-01 to 2024-08-08, end exclusive)
START_DATE = "20240801"
END_DATE = "20240808"

LAT, LON = 34.300576, -118.792919
SPECIES = "CH4"
# =====================================================================


def load_period_mean(prior_cache_dir, start_date, end_date):
    """Average every daily HEMCO_sa_diagnostics file in [start_date, end_date)."""
    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")

    files = sorted(glob.glob(os.path.join(prior_cache_dir, "HEMCO_sa_diagnostics.*.nc")))
    matched = []
    for f in files:
        # filename pattern: HEMCO_sa_diagnostics.YYYYMMDD0000.nc
        datestr = os.path.basename(f).split(".")[1][:8]
        file_date = pd.to_datetime(datestr, format="%Y%m%d")
        if start <= file_date < end:
            matched.append(f)

    if not matched:
        raise FileNotFoundError(
            f"No HEMCO_sa_diagnostics files found in {prior_cache_dir} "
            f"for [{start_date}, {end_date})"
        )

    print(f"Averaging {len(matched)} file(s):")
    for f in matched:
        print(f"  {os.path.basename(f)}")

    datasets = []
    for f in matched:
        ds = xr.load_dataset(f)
        if "anchor" in ds.data_vars:
            ds = ds.drop_vars("anchor")
        datasets.append(ds)

    combined = xr.concat(datasets, dim="time")
    return combined.mean(dim="time")


def main():
    ds = load_period_mean(PRIOR_CACHE_DIR, START_DATE, END_DATE)

    near = ds.sel(lat=LAT, lon=LON, method="nearest")
    print()
    print(f"Nearest grid cell: ({float(near.lat):.5f}, {float(near.lon):.5f})")

    area_m2 = float(near["AREA"].values)
    print(f"Cell area: {area_m2:.4e} m2 = {area_m2 / 1e6:.2f} km2")
    print()

    sector_vars = [v for v in ds.data_vars if v.startswith(f"Emis{SPECIES}_")]
    rows = []
    for v in sector_vars:
        val_kg_m2_s = float(near[v].values)
        kg_hr = val_kg_m2_s * area_m2 * 3600
        rows.append((v, val_kg_m2_s, kg_hr))

    total_kg_hr = next((r[2] for r in rows if r[0] == f"Emis{SPECIES}_Total"), None)
    rows.sort(key=lambda r: -abs(r[2]))

    print(f"{'sector':<28} {'kg/m2/s':>14} {'kg/hr (cell)':>14} {'% of total':>12}")
    for v, val, kg_hr in rows:
        pct = f"{100 * kg_hr / total_kg_hr:.1f}%" if total_kg_hr else "n/a"
        print(f"{v:<28} {val:>14.3e} {kg_hr:>14.2f} {pct:>12}")


if __name__ == "__main__":
    main()
