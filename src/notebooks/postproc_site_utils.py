"""
Shared helpers for site-level post-processing notebooks: pull a single
lat/lon time series of prior/posterior concentrations and emissions out
of an IMI Kalman-filter run directory (plus, optionally, a standalone
GEOS-Chem run used as the prior-concentration source).

Every function here takes paths as arguments -- nothing is hardcoded to
a specific RunName or run directory, so the same functions work for any
IMI run or standalone GEOS-Chem output directory you point them at.
"""
import glob
import os
import pickle
import re

import pandas as pd
import xarray as xr

from src.inversion_scripts.utils import get_period_mean_emissions, get_posterior_emissions


def list_periods(run_dir):
    """
    Return a sorted list of (period_number, period_dir_path) for every
    kf_inversions/period{N} directory under an IMI Kalman-mode run_dir.
    """
    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods = []
    for name in os.listdir(kf_dir):
        m = re.fullmatch(r"period(\d+)", name)
        if m:
            periods.append((int(m.group(1)), os.path.join(kf_dir, name)))
    return sorted(periods, key=lambda x: x[0])


def load_surface_concentration_timeseries(outputdir, lat, lon, species="CH4", start_date=None, end_date=None):
    """
    Load a surface-level (lev=0) time series, in ppb, at the grid cell
    nearest (lat, lon), from a directory of GEOSChem.SpeciesConc.*.nc4
    files.

    Works for any OutputDir -- an IMI run's posterior_run/OutputDir,
    an IMI run's jacobian_runs/{RunName}_0000/OutputDir (the prior/base
    case, if still present), or a standalone GEOS-Chem run's OutputDir.

    start_date/end_date (optional, anything pd.to_datetime accepts, inclusive of
    both ends) filter by the date embedded in each file's name before opening
    anything -- worth using whenever outputdir holds many more files than you
    actually need (e.g. a standalone run spanning the whole multi-year Kalman
    run, when you only want a few weeks of it): only the needed files get
    opened, not the whole directory.

    Returns an xr.DataArray indexed by time, or None if no files are found.
    """
    all_files = glob.glob(os.path.join(outputdir, "GEOSChem.SpeciesConc.*.nc4"))
    files = sorted(
        f for f in all_files if "Copy" not in f and not os.path.basename(f).startswith(".")
    )
    if start_date is not None or end_date is not None:
        start_ts = pd.to_datetime(start_date) if start_date is not None else pd.Timestamp.min
        end_ts = pd.to_datetime(end_date) if end_date is not None else pd.Timestamp.max

        def _file_date(f):
            m = re.search(r"(\d{8})_\d{4}z", os.path.basename(f))
            return pd.to_datetime(m.group(1), format="%Y%m%d") if m else None

        files = [f for f in files if (_file_date(f) is not None) and (start_ts <= _file_date(f) <= end_ts)]
    if not files:
        return None

    var = f"SpeciesConcVV_{species}"

    def preprocess(ds):
        return ds[[var]].isel(lev=0).sel(lat=lat, lon=lon, method="nearest")

    ds = xr.open_mfdataset(
        files,
        preprocess=preprocess,
        combine="nested",
        concat_dim="time",
        chunks={"time": 200},
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).drop_duplicates(dim="time", keep="first")

    da = (ds[var] * 1e9).rename(f"{species}_ppb")
    da.attrs["units"] = "ppb"
    return da.compute()


def load_area_averaged_concentration_timeseries(
    outputdir, lat, lon, half_width_deg=0.5, species="CH4"
):
    """
    Load a surface-level (lev=0) time series, in ppb, spatially averaged
    (cosine-latitude-weighted) over a lat/lon box of +/- half_width_deg
    centered on (lat, lon), from a directory of GEOSChem.SpeciesConc.*.nc4
    files.

    Useful alongside load_surface_concentration_timeseries (single nearest
    grid cell) to distinguish a genuine regional-scale concentration bias
    between two runs from fine-scale representation differences that should
    average out over a broader area -- e.g. comparing two resolutions: if a
    point-to-point bias mostly vanishes once area-averaged, it's more likely
    a fine-scale/numerical difference than a real regional signal.

    Returns an xr.DataArray indexed by time, or None if no files are found.
    """
    import numpy as np

    all_files = glob.glob(os.path.join(outputdir, "GEOSChem.SpeciesConc.*.nc4"))
    files = sorted(
        f for f in all_files if "Copy" not in f and not os.path.basename(f).startswith(".")
    )
    if not files:
        return None

    var = f"SpeciesConcVV_{species}"

    def preprocess(ds):
        sub = ds[[var]].isel(lev=0).sel(
            lat=slice(lat - half_width_deg, lat + half_width_deg),
            lon=slice(lon - half_width_deg, lon + half_width_deg),
        )
        weights = np.cos(np.deg2rad(sub["lat"]))
        return sub.weighted(weights).mean(dim=["lat", "lon"], keep_attrs=True)

    ds = xr.open_mfdataset(
        files,
        preprocess=preprocess,
        combine="nested",
        concat_dim="time",
        chunks={"time": 200},
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).drop_duplicates(dim="time", keep="first")

    da = (ds[var] * 1e9).rename(f"{species}_ppb")
    da.attrs["units"] = "ppb"
    da.attrs["box_half_width_deg"] = half_width_deg
    return da.compute()


def load_domain_average_at_time(outputdir, target_time, species="CH4"):
    """
    Domain-wide (cosine-latitude-weighted) average surface CH4 at a single
    point in time, without touching the rest of the run's output.

    Output is one file per day (GEOSChem.SpeciesConc.YYYYMMDD_0000z.nc4), so
    this goes straight to the exact file for target_time's date -- no
    directory scan, no opening every file in the run like
    load_domain_averaged_concentration_timeseries does. Much cheaper when
    you only want to compare a specific time (or a handful of them) rather
    than build a full time series.

    Returns (domain_mean_ppb, actual_time_matched) or (None, None) if that
    day's file doesn't exist. actual_time_matched may differ slightly from
    target_time (nearest available hour within that day's file).
    """
    import numpy as np

    target_time = pd.Timestamp(target_time)
    fname = f"GEOSChem.SpeciesConc.{target_time.strftime('%Y%m%d')}_0000z.nc4"
    fpath = os.path.join(outputdir, fname)
    if not os.path.exists(fpath):
        return None, None

    var = f"SpeciesConcVV_{species}"
    ds = xr.open_dataset(fpath)
    da = ds[var].isel(lev=0).sel(time=target_time, method="nearest")
    weights = np.cos(np.deg2rad(da["lat"]))
    domain_mean = float((da.weighted(weights).mean(dim=["lat", "lon"])) * 1e9)
    actual_time = da["time"].values

    return domain_mean, actual_time


def load_domain_averaged_concentration_timeseries(outputdir, species="CH4"):
    """
    Load a surface-level (lev=0) time series, in ppb, spatially averaged
    (cosine-latitude-weighted) over the *entire* lat/lon domain present in
    the file -- i.e. every grid cell, not a box around one site. Useful as
    the broadest possible check of whether two runs differ systematically
    (a domain-wide bias) versus only locally near a specific site.

    Returns an xr.DataArray indexed by time, or None if no files are found.
    """
    import numpy as np

    all_files = glob.glob(os.path.join(outputdir, "GEOSChem.SpeciesConc.*.nc4"))
    files = sorted(
        f for f in all_files if "Copy" not in f and not os.path.basename(f).startswith(".")
    )
    if not files:
        return None

    var = f"SpeciesConcVV_{species}"

    def preprocess(ds):
        sub = ds[[var]].isel(lev=0)
        weights = np.cos(np.deg2rad(sub["lat"]))
        return sub.weighted(weights).mean(dim=["lat", "lon"], keep_attrs=True)

    ds = xr.open_mfdataset(
        files,
        preprocess=preprocess,
        combine="nested",
        concat_dim="time",
        chunks={"time": 200},
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).drop_duplicates(dim="time", keep="first")

    da = (ds[var] * 1e9).rename(f"{species}_ppb")
    da.attrs["units"] = "ppb"
    return da.compute()


def load_site_emissions_timeseries(run_dir, lat, lon, species="CH4", periods=None):
    """
    Build a period-indexed DataFrame of prior/posterior total emissions
    (kg/m2/s, at the grid cell nearest (lat, lon)) for an IMI Kalman-mode
    run_dir. Periods whose posterior scale factors haven't been written
    yet (archive_sf/posterior_sf_period{N}.nc missing) are skipped.

    Also includes the nearest grid cell's area (area_m2, from the prior
    emissions file's "AREA" field) so per-area rates (kg/m2/s) can be
    converted to an absolute mass rate for that one cell (kg/m2/s * area_m2
    = kg/s).

    `periods`, if given, restricts to a specific list of period numbers;
    otherwise every period listed in run_dir/periods.csv is attempted.
    """
    prior_cache_path = os.path.join(run_dir, "hemco_prior_emis", "OutputDir")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    var = f"Emis{species}_Total"
    rows = []
    for p in periods:
        sf_path = os.path.join(run_dir, "archive_sf", f"posterior_sf_period{p}.nc")
        if not os.path.exists(sf_path):
            continue

        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        prior_ds = get_period_mean_emissions(prior_cache_path, p, periods_csv_path)
        scale_ds = xr.load_dataset(sf_path)
        posterior_ds = get_posterior_emissions(prior_ds, scale_ds, species)

        prior_val = float(prior_ds[var].sel(lat=lat, lon=lon, method="nearest").values)
        posterior_val = float(posterior_ds[var].sel(lat=lat, lon=lon, method="nearest").values)
        area_m2 = float(prior_ds["AREA"].sel(lat=lat, lon=lon, method="nearest").values)

        rows.append(
            {
                "period": p,
                "start": start,
                "end": end,
                "date": midpoint,
                "prior_emis_kg_m2_s": prior_val,
                "posterior_emis_kg_m2_s": posterior_val,
                "area_m2": area_m2,
            }
        )

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def load_site_averaging_kernel_timeseries(run_dir, lat, lon, periods=None):
    """
    Build a period-indexed DataFrame of the averaging kernel sensitivity
    (diagonal of A, the posterior-minus-prior sensitivity matrix) and the
    posterior error variance (diagonal of S_post), at the grid cell nearest
    (lat, lon), for an IMI Kalman-mode run_dir.

    Both come from each period's kf_inversions/period{N}/gridded_posterior.nc
    (or gridded_posterior_ln.nc, if the run used LognormalErrors) --
    make_gridded_posterior.py already broadcasts the per-state-vector-element
    A/S_post value onto every native lat/lon pixel belonging to that element,
    so .sel(..., method="nearest") is correct here even if this site's state
    vector element is a multi-pixel cluster rather than a single native
    pixel -- there is no separate lat/lon-to-state-vector-index lookup
    needed.

    Periods missing a gridded_posterior(_ln).nc (not yet inverted, or
    inversion failed) are skipped. `periods`, if given, restricts to a
    specific list of period numbers; otherwise every period listed in
    run_dir/periods.csv is attempted.
    """
    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    rows = []
    for p in periods:
        period_dir = os.path.join(kf_dir, f"period{p}")
        gridded_path = os.path.join(period_dir, "gridded_posterior.nc")
        if not os.path.exists(gridded_path):
            gridded_path = os.path.join(period_dir, "gridded_posterior_ln.nc")
        if not os.path.exists(gridded_path):
            continue

        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        ds = xr.load_dataset(gridded_path)
        near = ds.sel(lat=lat, lon=lon, method="nearest")

        rows.append(
            {
                "period": p,
                "start": start,
                "end": end,
                "date": midpoint,
                "averaging_kernel": float(near["A"].values),
                "s_post": float(near["S_post"].values),
            }
        )

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def load_site_obs_density_timeseries(run_dir, lat, lon, periods=None):
    """
    Count blended-TROPOMI superobservations (and the underlying raw soundings
    they were averaged from) landing in the native grid cell nearest
    (lat, lon), per period, for an IMI Kalman-mode run_dir.

    Reads each period's kf_inversions/period{N}/data_converted/*.pkl files --
    the same obs_GC arrays invert.py itself uses (columns: [0] observed
    satellite value, [1] simulated GC value, [2] lon, [3] lat, [4] number of
    raw soundings averaged into that superobs; see
    operators/satellite_operator.py). The site's grid cell bounds are derived
    from this run's own StateVector.nc lat/lon spacing, so the exact
    containing pixel is used regardless of the run's resolution.

    Low observation density at a site directly explains a low averaging
    kernel sensitivity there (see load_site_averaging_kernel_timeseries) --
    plotting the two together distinguishes "this cell is poorly observed"
    from "this cell is observed but the inversion still isn't constraining
    it," which point to different causes (data density vs. clustering/
    regularization).

    Periods missing a data_converted directory are skipped. `periods`, if
    given, restricts to a specific list of period numbers; otherwise every
    period listed in run_dir/periods.csv is attempted.
    """
    state_vector_path = os.path.join(run_dir, "StateVector.nc")
    sv = xr.load_dataset(state_vector_path).squeeze()
    lat0 = float(sv.lat.sel(lat=lat, method="nearest").values)
    lon0 = float(sv.lon.sel(lon=lon, method="nearest").values)
    dlat = float(sv.lat[1] - sv.lat[0])
    dlon = float(sv.lon[1] - sv.lon[0])
    lat_lo, lat_hi = lat0 - dlat / 2, lat0 + dlat / 2
    lon_lo, lon_hi = lon0 - dlon / 2, lon0 + dlon / 2

    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    rows = []
    for p in periods:
        conv_dir = os.path.join(kf_dir, f"period{p}", "data_converted")
        if not os.path.isdir(conv_dir):
            continue

        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        n_superobs_total = 0
        n_superobs_site = 0
        n_raw_soundings_site = 0.0
        for f in glob.glob(os.path.join(conv_dir, "*.pkl")):
            with open(f, "rb") as fh:
                obs_GC = pickle.load(fh)["obs_GC"]
            n_superobs_total += obs_GC.shape[0]
            lon_vals, lat_vals, obs_count = obs_GC[:, 2], obs_GC[:, 3], obs_GC[:, 4]
            sel = (
                (lat_vals >= lat_lo) & (lat_vals <= lat_hi)
                & (lon_vals >= lon_lo) & (lon_vals <= lon_hi)
            )
            n_superobs_site += int(sel.sum())
            n_raw_soundings_site += float(obs_count[sel].sum())

        rows.append(
            {
                "period": p,
                "start": start,
                "end": end,
                "date": midpoint,
                "n_superobs": n_superobs_site,
                "n_raw_soundings": n_raw_soundings_site,
                "n_superobs_domain_total": n_superobs_total,
            }
        )

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def load_site_jacobian_footprint(run_dir, lat, lon, periods=None):
    """
    For each Kalman period, find blended-TROPOMI superobservations at the grid cell
    nearest (lat, lon) (same matching logic as load_site_obs_density_timeseries) and
    pull the corresponding row(s) of that period's Jacobian K matrix from
    kf_inversions/period{N}/data_converted/*.pkl -- the same K invert.py itself uses to
    build the inversion, and (unlike the raw jacobian_runs/ perturbation output, which
    CleanUpJacobianRuns deletes after every period) it survives on disk indefinitely.

    K's rows are satellite superobservations, columns are state vector elements: each
    entry is the sensitivity of that superobservation's simulated column to a unit
    (i.e. 100%) change in one state vector element's emissions scale factor, in raw
    mol/mol -- converted to ppb here via *1e9, matching invert.py's own conversion.
    This is a genuine transport-mediated "footprint": nonzero entries at elements other
    than the site's own grid cell reflect CH4 emitted elsewhere and advected into the
    site's column over the averaging period, not just the site's local emissions.

    If more than one superobs landed in the cell that period (multiple orbit passes),
    their K rows are averaged. Trailing boundary-condition columns (state vector
    elements beyond StateVector.nc's own max label -- present whenever OptimizeBCs is
    on) are dropped, since they represent lateral inflow sensitivity, not any grid
    cell's emissions.

    Returns a tuple (results, is_buffer):
      - results: dict, period_number -> {
            "date": pd.Timestamp (period midpoint),
            "n_obs": int,                     # superobs matched this period (0 if none)
            "gridded": xr.DataArray or None,  # (lat, lon), ppb per unit scale-factor change;
                                               # None if n_obs == 0 (no observation that week --
                                               # the same data-density gap load_site_obs_density_timeseries
                                               # surfaces, viewed from the influence side instead of
                                               # the observation-count side)
        }
      - is_buffer: xr.DataArray (lat, lon) of bool -- True for grid cells belonging to one of
        the `nBufferClusters` buffer (background) state vector elements, i.e. state vector id
        > (max id - nBufferClusters). `nBufferClusters` is read from this run's own
        config_{RunName}.yml (RunName inferred from run_dir's own basename, same convention IMI
        itself uses everywhere else). Lets callers (see plot_footprint_map's mask_buffer) hide
        the buffer's large, area-aggregated cells from a map without needing to touch the
        underlying values.
    """
    import numpy as np
    from src.utilities.config_utils import load_config

    state_vector_path = os.path.join(run_dir, "StateVector.nc")
    sv = xr.load_dataset(state_vector_path).squeeze()
    labels = sv["StateVector"]
    lat0 = float(labels.lat.sel(lat=lat, method="nearest").values)
    lon0 = float(labels.lon.sel(lon=lon, method="nearest").values)
    dlat = float(labels.lat[1] - labels.lat[0])
    dlon = float(labels.lon[1] - labels.lon[0])
    lat_lo, lat_hi = lat0 - dlat / 2, lat0 + dlat / 2
    lon_lo, lon_hi = lon0 - dlon / 2, lon0 + dlon / 2

    n_sv = int(np.nanmax(labels.values))  # emission-element columns only; BC columns excluded
    sv_values = labels.values
    invalid = np.isnan(sv_values)
    sv_idx_int = np.where(invalid, 1, sv_values).astype(int)

    run_name = os.path.basename(os.path.normpath(run_dir))
    config_path = os.path.join(run_dir, f"config_{run_name}.yml")
    # validate_hierarchy=False: only nBufferClusters is needed here, and older runs' config
    # files (pre-species-nesting schema, e.g. flat top-level PriorErrorOH/OptimizeOH/UseWaterObs)
    # fail load_config's current strict validation even though the one key this function actually
    # reads is unaffected -- skip validation rather than require every run's config to be
    # migrated just to plot its footprint.
    n_buffer = int(load_config(config_path, validate_hierarchy=False)["nBufferClusters"])
    last_roi_element = n_sv - n_buffer
    is_buffer = xr.DataArray(
        (sv_values > last_roi_element) & ~invalid,
        coords={"lat": labels.lat, "lon": labels.lon}, dims=["lat", "lon"],
        name="is_buffer",
    )

    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    results = {}
    for p in periods:
        conv_dir = os.path.join(kf_dir, f"period{p}", "data_converted")
        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        matched_rows = []
        if os.path.isdir(conv_dir):
            for f in glob.glob(os.path.join(conv_dir, "*.pkl")):
                with open(f, "rb") as fh:
                    d = pickle.load(fh)
                obs_GC = d["obs_GC"]
                lon_v, lat_v = obs_GC[:, 2], obs_GC[:, 3]
                sel = (
                    (lat_v >= lat_lo) & (lat_v <= lat_hi)
                    & (lon_v >= lon_lo) & (lon_v <= lon_hi)
                )
                if sel.any():
                    matched_rows.append(d["K"][sel, :])

        if not matched_rows:
            results[p] = {"date": midpoint, "n_obs": 0, "gridded": None}
            continue

        K_stack = np.concatenate(matched_rows, axis=0)
        K_avg = np.mean(K_stack, axis=0) * 1e9  # mol/mol -> ppb, matches invert.py
        emis_part = K_avg[:n_sv]

        gridded = emis_part[sv_idx_int - 1]
        gridded = np.where(invalid, np.nan, gridded)
        gridded_da = xr.DataArray(
            gridded, coords={"lat": labels.lat, "lon": labels.lon}, dims=["lat", "lon"],
            name="jacobian_ppb_per_unit_sf",
        )
        results[p] = {"date": midpoint, "n_obs": int(K_stack.shape[0]), "gridded": gridded_da}

    return results, is_buffer


def load_or_build_site_footprint(
    site_name, lat, lon, run_dir, save_dir, periods=None, force_reload=False
):
    """
    Fast-path, cached wrapper around load_site_jacobian_footprint: stacks every
    period's gridded footprint (plus n_obs per period) into one NetCDF,
    SAVE_DIR/{site}_footprint.nc, dims (period, lat, lon). Reading that back is much
    faster than rescanning every period's data_converted/*.pkl files, which can each
    be several MB (a full n_superobs x ~1006-element Jacobian per satellite file).

    periods=None (default) covers the whole run, same as before, and caches to
    {site}_footprint.nc. Pass an explicit list (e.g. a handful of periods around one
    event) to only compute/cache those -- written to a separate
    {site}_footprint_p{first}-{last}.nc file so it never clobbers the full-run cache.

    Pass force_reload=True to ignore an existing cache and recompute (e.g. once more
    Kalman periods have finished).

    Returns an xr.Dataset with data variables "jacobian_ppb_per_unit_sf"
    (period, lat, lon), "n_obs" (period,), and "is_buffer" (lat, lon) -- True for grid
    cells belonging to a buffer (not region-of-interest) state vector element, see
    load_site_jacobian_footprint -- and a "date" coordinate on period.
    """
    import numpy as np

    safe_name = site_name.replace(" ", "_")
    if periods is None:
        cache_path = os.path.join(save_dir, f"{safe_name}_footprint.nc")
    else:
        periods = sorted(periods)
        cache_path = os.path.join(
            save_dir, f"{safe_name}_footprint_p{periods[0]}-{periods[-1]}.nc"
        )

    if os.path.exists(cache_path) and not force_reload:
        print(f"[{site_name}] loading footprint cache: {cache_path}")
        return xr.load_dataset(cache_path)

    print(f"[{site_name}] computing per-period Jacobian footprints from source "
          f"(this can take a while)...")
    results, is_buffer = load_site_jacobian_footprint(run_dir, lat, lon, periods=periods)
    periods = sorted(results.keys())

    lat_coord = lon_coord = None
    for p in periods:
        if results[p]["gridded"] is not None:
            lat_coord = results[p]["gridded"].lat
            lon_coord = results[p]["gridded"].lon
            break
    if lat_coord is None:
        sv = xr.load_dataset(os.path.join(run_dir, "StateVector.nc")).squeeze()
        lat_coord, lon_coord = sv.lat, sv.lon

    grids, n_obs_list, dates = [], [], []
    for p in periods:
        r = results[p]
        dates.append(r["date"])
        n_obs_list.append(r["n_obs"])
        if r["gridded"] is not None:
            grids.append(r["gridded"].values)
        else:
            grids.append(np.full((len(lat_coord), len(lon_coord)), np.nan))

    ds = xr.Dataset(
        {
            "jacobian_ppb_per_unit_sf": (["period", "lat", "lon"], np.stack(grids)),
            "n_obs": (["period"], n_obs_list),
            "is_buffer": (["lat", "lon"], is_buffer.values),
        },
        coords={
            "period": periods,
            "date": ("period", dates),
            "lat": lat_coord, "lon": lon_coord,
        },
    )
    ds.attrs.update({"site_name": site_name, "lat": lat, "lon": lon})

    os.makedirs(save_dir, exist_ok=True)
    ds.to_netcdf(cache_path)
    print(f"[{site_name}] cached to {cache_path}")
    return ds


def load_site_ak_row(run_dir, lat, lon, periods=None):
    """
    For each Kalman period, pull the row of the full averaging kernel matrix A
    corresponding to the site's own state vector element, from
    kf_inversions/period{N}/inversion_result.nc's "A" (nvar1, nvar2) array --
    the same matrix load_site_averaging_kernel_timeseries only reads the
    diagonal of. A[i, j] = d(retrieved state at i) / d(true state at j), so
    row i (i = the site's own element) answers: "if the TRUE emissions at
    every OTHER state vector element were different, how much would that
    change the site's own RETRIEVED value?" -- i.e. how much of the site's
    posterior estimate is genuine local information vs. smoothed-in influence
    from elsewhere. (The other direction -- how the site's own true state
    would smear into other cells' retrievals -- is column i, i.e.
    A[:, site_idx]; not what this function returns, but the same A array has
    it if ever needed.)

    Dimensionless, and unlike the Jacobian K (all positive, spans orders of
    magnitude), entries here are typically small and can be negative
    (anti-correlated retrieval error) -- expect a diverging colormap, not the
    footprint's log-scale one (see plot_ak_row_map).

    A's own diagonal entry (row i, column i) is exactly the scalar
    "averaging_kernel" value load_site_averaging_kernel_timeseries/
    gridded_posterior.nc's "A" field already exposes -- returned here too, as
    ak_diagonal, so both views are cross-checkable from the same source.

    inversion_result.nc's state vector ordering matches the Jacobian's: the
    first n_sv columns are emission elements (ROI + buffer, native
    StateVector.nc labels), any trailing columns are the 4 boundary-condition
    elements (N/S/E/W, only present if OptimizeBCs) -- BC columns are returned
    separately (bc_row) rather than gridded, same rationale as
    load_site_jacobian_footprint.

    Returns a tuple (results, is_buffer), same shape as
    load_site_jacobian_footprint:
      - results: dict, period_number -> {
            "date": pd.Timestamp,
            "ak_diagonal": float or nan (if this period has no inversion_result.nc),
            "gridded": xr.DataArray (lat, lon) or None,
            "bc_row": dict {"North","South","East","West"} or None,
        }
      - is_buffer: xr.DataArray (lat, lon) of bool, same definition as
        load_site_jacobian_footprint's.
    """
    import numpy as np
    from src.utilities.config_utils import load_config

    state_vector_path = os.path.join(run_dir, "StateVector.nc")
    sv = xr.load_dataset(state_vector_path).squeeze()
    labels = sv["StateVector"]

    n_sv = int(np.nanmax(labels.values))
    sv_values = labels.values
    invalid = np.isnan(sv_values)
    sv_idx_int = np.where(invalid, 1, sv_values).astype(int)

    run_name = os.path.basename(os.path.normpath(run_dir))
    config_path = os.path.join(run_dir, f"config_{run_name}.yml")
    # validate_hierarchy=False: only nBufferClusters is needed here, and older runs' config
    # files (pre-species-nesting schema, e.g. flat top-level PriorErrorOH/OptimizeOH/UseWaterObs)
    # fail load_config's current strict validation even though the one key this function actually
    # reads is unaffected -- skip validation rather than require every run's config to be
    # migrated just to plot its footprint.
    n_buffer = int(load_config(config_path, validate_hierarchy=False)["nBufferClusters"])
    last_roi_element = n_sv - n_buffer
    is_buffer = xr.DataArray(
        (sv_values > last_roi_element) & ~invalid,
        coords={"lat": labels.lat, "lon": labels.lon}, dims=["lat", "lon"],
        name="is_buffer",
    )

    site_elem = int(labels.sel(lat=lat, lon=lon, method="nearest").values)
    site_idx0 = site_elem - 1

    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_df = pd.read_csv(os.path.join(run_dir, "periods.csv"))
    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    results = {}
    for p in periods:
        ir_path = os.path.join(kf_dir, f"period{p}", "inversion_result.nc")
        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        if not os.path.exists(ir_path):
            results[p] = {"date": midpoint, "ak_diagonal": np.nan, "gridded": None, "bc_row": None}
            continue

        A = xr.load_dataset(ir_path)["A"].values
        row = A[site_idx0, :]
        emis_row = row[:n_sv]
        bc_row_vals = row[n_sv:]

        gridded = emis_row[sv_idx_int - 1]
        gridded = np.where(invalid, np.nan, gridded)
        gridded_da = xr.DataArray(
            gridded, coords={"lat": labels.lat, "lon": labels.lon}, dims=["lat", "lon"],
            name="ak_row_at_site",
        )

        bc_row = None
        if bc_row_vals.size >= 4:
            bc_row = {
                "North": float(bc_row_vals[0]), "South": float(bc_row_vals[1]),
                "East": float(bc_row_vals[2]), "West": float(bc_row_vals[3]),
            }

        results[p] = {
            "date": midpoint,
            "ak_diagonal": float(emis_row[site_idx0]),
            "gridded": gridded_da,
            "bc_row": bc_row,
        }

    return results, is_buffer


def load_or_build_site_ak_row(site_name, lat, lon, run_dir, save_dir, periods=None, force_reload=False):
    """
    Cached wrapper around load_site_ak_row, mirroring load_or_build_site_footprint:
    periods=None (whole run) caches to SAVE_DIR/{site}_ak_row.nc; an explicit
    periods list caches to {site}_ak_row_p{first}-{last}.nc.

    Returns an xr.Dataset with data variables "ak_row_at_site" (period, lat, lon),
    "ak_diagonal" (period,), "is_buffer" (lat, lon), and "bc_North"/"bc_South"/
    "bc_East"/"bc_West" (period,) -- and a "date" coordinate on period.
    """
    import numpy as np

    safe_name = site_name.replace(" ", "_")
    if periods is None:
        cache_path = os.path.join(save_dir, f"{safe_name}_ak_row.nc")
    else:
        periods = sorted(periods)
        cache_path = os.path.join(save_dir, f"{safe_name}_ak_row_p{periods[0]}-{periods[-1]}.nc")

    if os.path.exists(cache_path) and not force_reload:
        print(f"[{site_name}] loading AK-row cache: {cache_path}")
        return xr.load_dataset(cache_path)

    print(f"[{site_name}] computing per-period averaging-kernel rows from source...")
    results, is_buffer = load_site_ak_row(run_dir, lat, lon, periods=periods)
    periods = sorted(results.keys())

    lat_coord = lon_coord = None
    for p in periods:
        if results[p]["gridded"] is not None:
            lat_coord = results[p]["gridded"].lat
            lon_coord = results[p]["gridded"].lon
            break
    if lat_coord is None:
        sv = xr.load_dataset(os.path.join(run_dir, "StateVector.nc")).squeeze()
        lat_coord, lon_coord = sv.lat, sv.lon

    grids, ak_diag_list, dates = [], [], []
    bc_cols = {"North": [], "South": [], "East": [], "West": []}
    for p in periods:
        r = results[p]
        dates.append(r["date"])
        ak_diag_list.append(r["ak_diagonal"])
        if r["gridded"] is not None:
            grids.append(r["gridded"].values)
        else:
            grids.append(np.full((len(lat_coord), len(lon_coord)), np.nan))
        for k in bc_cols:
            bc_cols[k].append(r["bc_row"][k] if r["bc_row"] is not None else np.nan)

    ds = xr.Dataset(
        {
            "ak_row_at_site": (["period", "lat", "lon"], np.stack(grids)),
            "ak_diagonal": (["period"], ak_diag_list),
            "is_buffer": (["lat", "lon"], is_buffer.values),
            "bc_North": (["period"], bc_cols["North"]),
            "bc_South": (["period"], bc_cols["South"]),
            "bc_East": (["period"], bc_cols["East"]),
            "bc_West": (["period"], bc_cols["West"]),
        },
        coords={
            "period": periods,
            "date": ("period", dates),
            "lat": lat_coord, "lon": lon_coord,
        },
    )
    ds.attrs.update({"site_name": site_name, "lat": lat, "lon": lon})

    os.makedirs(save_dir, exist_ok=True)
    ds.to_netcdf(cache_path)
    print(f"[{site_name}] cached to {cache_path}")
    return ds


def compute_ak_row_color_range(ds, pct=99, mask_buffer=True):
    """
    Shared vabs (symmetric, since AK-row values can be negative) across every
    period in a load_or_build_site_ak_row dataset, for a consistent diverging
    color scale across a multi-period figure. vabs is the pct-th percentile of
    |ak_row_at_site| across all periods.

    mask_buffer=True (default) excludes buffer-region cells from the
    percentile calculation, via ds["is_buffer"] if present -- same rationale
    as compute_footprint_color_range.
    """
    import numpy as np

    vals_da = ds["ak_row_at_site"]
    if mask_buffer and "is_buffer" in ds:
        vals_da = vals_da.where(~ds["is_buffer"])
    vals = vals_da.values
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1e-4
    return max(float(np.nanpercentile(np.abs(vals), pct)), 1e-6)


def plot_ak_row_map(
    ds, period, site_name, lat, lon, ax=None, vabs=None, cmap="RdBu_r",
    mask_buffer=True, zoom_to_data=True, extent=None, save_path=None,
):
    """
    Single-period map of the averaging kernel row at one site (from
    load_or_build_site_ak_row): how much a hypothetical change in the TRUE
    state at each grid cell would change the site's own RETRIEVED value that
    period. Diverging color scale (values can be negative), unlike
    plot_footprint_map's log-scale one -- see load_site_ak_row's docstring for
    why this is a different kind of quantity than the Jacobian footprint.

    The title includes this period's ak_diagonal (the site's own self-
    sensitivity, i.e. this map's own center pixel value) for quick reference
    against load_site_averaging_kernel_timeseries's scalar time series.

    vabs, mask_buffer, zoom_to_data, extent all work the same way as
    plot_footprint_map's equivalents (vabs here defaults to this single
    period's own 99th-percentile |value| rather than a floor/ceiling pair,
    since there's no log scale to floor).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    row = ds.sel(period=period)
    date = pd.Timestamp(row["date"].values)
    ak_diag = float(row["ak_diagonal"].values)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 7))
    else:
        fig = ax.figure

    grid = row["ak_row_at_site"].values
    if mask_buffer and "is_buffer" in ds:
        grid = np.where(row["is_buffer"].values, np.nan, grid)

    finite = grid[np.isfinite(grid)]
    this_vabs = vabs if vabs is not None else (
        float(np.nanpercentile(np.abs(finite), 99)) if finite.size else 1e-4
    )
    this_vabs = max(this_vabs, 1e-6)

    mesh = ax.pcolormesh(
        row["lon"], row["lat"], grid,
        cmap=cmap, vmin=-this_vabs, vmax=this_vabs, shading="auto",
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(
        "Averaging kernel row at site (dimensionless)\n"
        "[sensitivity of site's own RETRIEVED value to TRUE state elsewhere]",
        fontsize=AXIS_LABEL_FONTSIZE - 1,
    )
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE - 1)

    ax.plot(
        lon, lat, marker="*", markersize=16,
        color="cyan", markeredgecolor="black", markeredgewidth=0.8,
    )
    ax.set_xlabel("Longitude", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Latitude", fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.set_title(
        f"{site_name} AK row -- {date:%b %d, %Y}  (self-sensitivity={ak_diag:.4f})",
        fontsize=TITLE_FONTSIZE, fontweight="bold",
    )

    if extent is None and zoom_to_data:
        extent = compute_footprint_extent(ds, var_name="ak_row_at_site")
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_ak_row_grid(
    ds, periods, site_name, lat, lon, cmap="RdBu_r", mask_buffer=True,
    zoom_to_data=True, save_path=None,
):
    """
    Static grid of plot_ak_row_map panels, one per period, on a shared
    diverging color scale (via compute_ak_row_color_range over just these
    periods) -- the AK-row equivalent of plot_footprint_grid, for a small
    handful of periods (e.g. the weeks around one event) where a full
    animation is overkill.

    Lays out periods left-to-right, top-to-bottom in roughly a square grid.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    periods = list(periods)
    n = len(periods)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    vabs = compute_ak_row_color_range(ds.sel(period=periods), mask_buffer=mask_buffer)
    extent = compute_footprint_extent(ds, var_name="ak_row_at_site") if zoom_to_data else None

    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 7 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax, p in zip(axes_flat, periods):
        plot_ak_row_map(
            ds, p, site_name, lat, lon, ax=ax, vabs=vabs,
            cmap=cmap, mask_buffer=mask_buffer, zoom_to_data=zoom_to_data, extent=extent,
        )
    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def load_site_bc_sensitivity_timeseries(run_dir, lat, lon, periods=None):
    """
    For each Kalman period, find blended-TROPOMI superobservations at the grid cell
    nearest (lat, lon) (same matching logic as load_site_jacobian_footprint /
    load_site_obs_density_timeseries) and pull the corresponding row(s) of the
    trailing 4 boundary-condition (BC) columns of that period's Jacobian K matrix --
    the lateral-inflow sensitivity that load_site_jacobian_footprint's gridded
    emissions map deliberately excludes, since it isn't tied to any grid cell.

    Column order is North, South, East, West (state vector elements
    bcThreshold+1..+4) -- confirmed via generate_BC_perturb_values() in
    src/components/jacobian_component/jacobian.sh, which writes each edge's ppb
    perturbation into geoschem_config.yml's CH4_boundary_condition_ppb_increase_NSEW
    in that order, matched to GEOS-Chem's own N/S/E/W parsing in input_mod.F90.

    Units -- and why these are NOT directly comparable to the emission-element
    values in load_site_jacobian_footprint's gridded map: each BC element is
    perturbed by a fixed +10 ppb increase at that edge (config key
    PerturbValueBCs), and K's BC columns are that perturbation's response already
    divided by 10 -- i.e. a clean, dimensionless "ppb of site response per ppb of
    boundary-inflow change" transfer coefficient, comparable across the 4
    directions and across periods. Emission elements, by contrast, are perturbed by
    a spatially-varying absolute flux increment (config key PerturbValue, tied to
    each cell's own prior emissions and, in Kalman mode, its nudged prior scale
    factor) and K's emission columns are normalized back to "ppb response per unit
    (i.e. 100%) scale-factor change" -- a fair basis for comparing emission cells
    to each other, but a fundamentally different kind of "unit" than the BC
    columns' ppb-per-ppb gain. Don't compare an emission element's value against a
    BC element's value directly.

    Returns a DataFrame with columns: period, date, n_obs, bc_North, bc_South,
    bc_East, bc_West. Periods with zero matched observations (n_obs == 0) get NaN
    for all four BC columns (same data-density gap as everywhere else in this
    module -- no observation that week means no Jacobian row at all).
    """
    import numpy as np

    state_vector_path = os.path.join(run_dir, "StateVector.nc")
    sv = xr.load_dataset(state_vector_path).squeeze()
    labels = sv["StateVector"]
    lat0 = float(labels.lat.sel(lat=lat, method="nearest").values)
    lon0 = float(labels.lon.sel(lon=lon, method="nearest").values)
    dlat = float(labels.lat[1] - labels.lat[0])
    dlon = float(labels.lon[1] - labels.lon[0])
    lat_lo, lat_hi = lat0 - dlat / 2, lat0 + dlat / 2
    lon_lo, lon_hi = lon0 - dlon / 2, lon0 + dlon / 2

    n_sv = int(np.nanmax(labels.values))  # emission elements end here; BC columns follow

    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)
    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    rows = []
    for p in periods:
        conv_dir = os.path.join(kf_dir, f"period{p}", "data_converted")
        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        matched_rows = []
        if os.path.isdir(conv_dir):
            for f in glob.glob(os.path.join(conv_dir, "*.pkl")):
                with open(f, "rb") as fh:
                    d = pickle.load(fh)
                obs_GC = d["obs_GC"]
                lon_v, lat_v = obs_GC[:, 2], obs_GC[:, 3]
                sel = (
                    (lat_v >= lat_lo) & (lat_v <= lat_hi)
                    & (lon_v >= lon_lo) & (lon_v <= lon_hi)
                )
                if sel.any():
                    matched_rows.append(d["K"][sel, :])

        if not matched_rows:
            rows.append({
                "period": p, "date": midpoint, "n_obs": 0,
                "bc_North": np.nan, "bc_South": np.nan,
                "bc_East": np.nan, "bc_West": np.nan,
            })
            continue

        K_stack = np.concatenate(matched_rows, axis=0)
        K_avg = np.mean(K_stack, axis=0) * 1e9  # mol/mol -> ppb, matches invert.py
        bc_part = K_avg[n_sv:n_sv + 4]

        rows.append({
            "period": p, "date": midpoint, "n_obs": int(K_stack.shape[0]),
            "bc_North": float(bc_part[0]), "bc_South": float(bc_part[1]),
            "bc_East": float(bc_part[2]), "bc_West": float(bc_part[3]),
        })

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def plot_bc_sensitivity_timeseries(bc_df, site_name, save_path=None):
    """
    Time series of the 4 boundary-condition transfer coefficients (North/South/
    East/West -- ppb of site response per ppb of boundary-inflow change, see
    load_site_bc_sensitivity_timeseries) at one site, one line per direction.
    Periods with no matched observation (NaN) simply leave a gap in each line.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    colors = {
        "bc_North": "tab:blue", "bc_South": "tab:orange",
        "bc_East": "tab:green", "bc_West": "tab:red",
    }
    markers = {"bc_North": "o", "bc_South": "s", "bc_East": "^", "bc_West": "d"}

    fig, ax = plt.subplots(figsize=(15, 6.5))
    for col in ["bc_North", "bc_South", "bc_East", "bc_West"]:
        ax.plot(
            bc_df["date"], bc_df[col], label=col.replace("bc_", ""),
            color=colors[col], marker=markers[col], markersize=4, linewidth=1.4,
        )
    ax.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax.set_ylabel(
        "Boundary transfer coefficient\n(ppb site response / ppb boundary change)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    ax.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(
        f"{site_name} -- Boundary-Condition Sensitivity by Direction",
        fontsize=TITLE_FONTSIZE, fontweight="bold",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=LEGEND_FONTSIZE, ncol=4)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def load_site_wind_timeseries(met_dir, lat, lon):
    """
    Load 10m wind (speed + meteorological direction) and PBL height at the grid
    cell nearest (lat, lon), from a directory of GEOSChem.StateMet.*.nc4 files with
    Met_U10M/Met_V10M/Met_PBLH saved -- e.g. the standalone prior run's OutputDir
    (see PRIOR_RUN_SETUP.md), which happens to save these as weekly means, one file
    per Kalman period -- so this lines up with this notebook family's cadence for
    free, no resampling needed. Coarse (weekly-mean) by design for now; a genuinely
    hourly comparison against ground-station data later would need the raw
    GEOS_FP_DerivedWinds archive instead (see site_met_review.ipynb's intro).

    wind_dir_deg is the meteorological convention -- the compass direction the wind
    is blowing FROM (0/360=from the north, 90=from the east, 180=from the south,
    270=from the west), matching how a wind rose or weather report describes wind,
    and directly comparable to load_site_bc_sensitivity_timeseries's N/S/E/W
    columns (see compute_wind_bc_agreement).

    Returns a DataFrame with columns: date, u10_ms, v10_ms, wind_speed_ms,
    wind_dir_deg, pblh_m -- sorted by date. One row per StateMet file found (skips
    any file that doesn't have all three variables).
    """
    import numpy as np

    files = sorted(glob.glob(os.path.join(met_dir, "GEOSChem.StateMet.*.nc4")))
    rows = []
    for f in files:
        ds = xr.open_dataset(f)
        if not {"Met_U10M", "Met_V10M", "Met_PBLH"}.issubset(ds.data_vars):
            continue
        near = ds.sel(lat=lat, lon=lon, method="nearest").isel(time=0)
        u10 = float(near["Met_U10M"].values)
        v10 = float(near["Met_V10M"].values)
        pblh = float(near["Met_PBLH"].values)
        speed = float(np.hypot(u10, v10))
        # meteorological "from" direction: 0=N, 90=E, 180=S, 270=W
        direction = float((270 - np.degrees(np.arctan2(v10, u10))) % 360)
        rows.append({
            "date": pd.Timestamp(near["time"].values),
            "u10_ms": u10, "v10_ms": v10,
            "wind_speed_ms": speed, "wind_dir_deg": direction,
            "pblh_m": pblh,
        })

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def load_or_build_site_wind(site_name, met_dir, lat, lon, save_dir, force_reload=False):
    """
    Cached wrapper around load_site_wind_timeseries: SAVE_DIR/{site}_wind_df.csv.
    Reading 74 small StateMet files is already fast (a few seconds), so this is
    mostly for consistency with the rest of the site-processing notebook family
    rather than a real performance need -- but keeps the door open for swapping in
    a heavier met source (e.g. hourly GEOS_FP_DerivedWinds) later without changing
    the notebook-facing call site.
    """
    safe_name = site_name.replace(" ", "_")
    cache_path = os.path.join(save_dir, f"{safe_name}_wind_df.csv")

    if os.path.exists(cache_path) and not force_reload:
        print(f"[{site_name}] loading wind cache: {cache_path}")
        return pd.read_csv(cache_path, parse_dates=["date"])

    print(f"[{site_name}] computing wind time series from source...")
    wind_df = load_site_wind_timeseries(met_dir, lat, lon)
    os.makedirs(save_dir, exist_ok=True)
    wind_df.to_csv(cache_path, index=False)
    print(f"[{site_name}] cached to {cache_path}")
    return wind_df


def plot_site_wind_timeseries(wind_df, site_name, save_path=None):
    """
    Three-panel time series for one site: wind speed (m/s), wind direction (deg,
    meteorological "from" convention, y-axis gridlines at the cardinal points),
    and PBL height (m) -- from load_site_wind_timeseries / load_or_build_site_wind.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

    ax1.plot(
        wind_df["date"], wind_df["wind_speed_ms"],
        color="tab:blue", marker="o", markersize=4, linewidth=1.4,
    )
    ax1.set_ylabel("Wind speed (m/s)", fontsize=AXIS_LABEL_FONTSIZE)
    ax1.set_title(f"{site_name} -- Model 10m Wind and PBL Height", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    ax2.plot(
        wind_df["date"], wind_df["wind_dir_deg"],
        color="tab:purple", marker="o", markersize=4, linestyle="None",
    )
    ax2.set_ylim(0, 360)
    ax2.set_yticks([0, 90, 180, 270, 360])
    ax2.set_yticklabels(["N", "E", "S", "W", "N"])
    ax2.set_ylabel("Wind from", fontsize=AXIS_LABEL_FONTSIZE)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    ax3.plot(
        wind_df["date"], wind_df["pblh_m"],
        color="tab:brown", marker="o", markersize=4, linewidth=1.4,
    )
    ax3.set_ylabel("PBL height (m)", fontsize=AXIS_LABEL_FONTSIZE)
    ax3.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    locator = mdates.AutoDateLocator()
    ax3.xaxis.set_major_locator(locator)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def plot_wind_rose(wind_df, site_name, n_dir_bins=16, speed_bins=(0, 2, 4, 6, 100), save_path=None):
    """
    Wind rose for one site: frequency of wind direction (16 compass bins by
    default), stacked/colored by speed bin, from load_site_wind_timeseries.
    Radial axis is % of periods; direction is the meteorological "from" convention
    (matching plot_site_wind_timeseries), with North at the top.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    df = wind_df.dropna(subset=["wind_dir_deg", "wind_speed_ms"])
    n = len(df)

    bin_width = 360 / n_dir_bins
    dir_bin = (np.round(df["wind_dir_deg"] / bin_width).astype(int) % n_dir_bins)
    speed_labels = [f"{speed_bins[i]}-{speed_bins[i+1]}" for i in range(len(speed_bins) - 2)]
    speed_labels.append(f"{speed_bins[-2]}+")
    speed_cat = pd.cut(
        df["wind_speed_ms"], bins=speed_bins, labels=speed_labels, right=False,
    )

    counts = (
        pd.crosstab(dir_bin, speed_cat)
        .reindex(index=range(n_dir_bins), columns=speed_labels, fill_value=0)
    )
    pct = counts / n * 100

    theta = np.deg2rad(np.arange(n_dir_bins) * bin_width)
    colors = plt.cm.viridis(np.linspace(0.15, 0.95, len(speed_labels)))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # clockwise, matching compass convention

    bottom = np.zeros(n_dir_bins)
    for label, color in zip(speed_labels, colors):
        vals = pct[label].values
        ax.bar(
            theta, vals, width=np.deg2rad(bin_width * 0.9), bottom=bottom,
            color=color, label=f"{label} m/s", edgecolor="white", linewidth=0.3,
        )
        bottom += vals

    ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax.set_xticklabels(["N", "E", "S", "W"], fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE - 1)
    ax.set_title(f"{site_name} -- Wind Rose (from direction)", fontsize=TITLE_FONTSIZE, fontweight="bold", pad=20)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.05), frameon=False, fontsize=LEGEND_FONTSIZE - 1)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def _wind_quadrant(deg):
    """North/East/South/West quadrant (45-deg-centered on each cardinal) for a
    meteorological "from" wind direction in degrees, or None if NaN."""
    import numpy as np

    if pd.isna(deg):
        return None
    deg = float(deg) % 360
    if deg >= 315 or deg < 45:
        return "North"
    if deg < 135:
        return "East"
    if deg < 225:
        return "South"
    return "West"


def compute_wind_bc_agreement(wind_df, bc_df):
    """
    Bucket each period's model wind direction into an N/S/E/W quadrant
    (_wind_quadrant) and compare against that period's dominant
    boundary-condition-sensitivity direction (see load_site_bc_sensitivity_timeseries)
    -- an internal-consistency check between two things both derived from the same
    model's transport, not an external validation (that comes later once ground
    wind data is available). Close agreement is expected; a mismatch would be worth
    digging into (e.g. wind direction right at a period boundary, or a period with
    very few observations making the BC estimate noisy).

    wind_df dates must be alignable with bc_df's periods by nearest date match
    (both are weekly, from the same run, but not guaranteed to share exact
    timestamps if periods.csv's Ends and StateMet's own weekly-mean timestamp
    differ).

    Returns a DataFrame with period, date, wind_dir_deg, wind_quadrant,
    bc_dominant_direction, agree (bool, NaN if either side is missing).
    """
    bc_cols = ["bc_North", "bc_South", "bc_East", "bc_West"]
    bc = bc_df.copy()
    has_all = bc[bc_cols].notna().all(axis=1)
    bc["bc_dominant_direction"] = None
    bc.loc[has_all, "bc_dominant_direction"] = (
        bc.loc[has_all, bc_cols].idxmax(axis=1).str.replace("bc_", "", regex=False)
    )

    merged = pd.merge_asof(
        bc[["period", "date", "bc_dominant_direction"]].sort_values("date"),
        wind_df[["date", "wind_dir_deg"]].sort_values("date"),
        on="date", direction="nearest",
    )
    merged["wind_quadrant"] = merged["wind_dir_deg"].apply(_wind_quadrant)

    agree = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    valid = merged["bc_dominant_direction"].notna() & merged["wind_quadrant"].notna()
    agree.loc[valid] = (
        merged.loc[valid, "wind_quadrant"] == merged.loc[valid, "bc_dominant_direction"]
    )
    merged["agree"] = agree

    return merged[["period", "date", "wind_dir_deg", "wind_quadrant", "bc_dominant_direction", "agree"]]


def load_site_sector_emissions_timeseries(run_dir, lat, lon, species="CH4", periods=None):
    """
    Like load_site_emissions_timeseries, but broken out by individual HEMCO
    sector (EmisCH4_Landfills, EmisCH4_Oil, EmisCH4_Wastewater, etc.)
    instead of just the aggregate EmisCH4_Total.

    get_posterior_emissions already scales every sector variable by that
    period's scale factor -- except EmisCH4_SoilAbsorb, which is held fixed
    since the soil sink isn't optimized (see get_posterior_emissions in
    src/inversion_scripts/utils.py) -- so the posterior sector values
    returned here are consistent with the aggregate posterior emissions used
    elsewhere in this notebook.

    Returns a "long" DataFrame (one row per period per sector) with columns:
    period, start, end, date, sector, prior_emis_kg_m2_s,
    posterior_emis_kg_m2_s, area_m2. Aggregate variables (*_Total,
    *_Total_ExclSoilAbs) are excluded -- only individual sectors are kept.

    This re-reads the same per-period HEMCO files as
    load_site_emissions_timeseries (it doesn't share results with that
    function), so calling both is roughly 2x the I/O of one -- fine for an
    occasional sector-breakdown analysis, but if you're doing this
    regularly, cache the result (e.g. to CSV) rather than recomputing on
    every notebook run.
    """
    prior_cache_path = os.path.join(run_dir, "hemco_prior_emis", "OutputDir")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    prefix = f"Emis{species}_"
    exclude = {f"{prefix}Total", f"{prefix}Total_ExclSoilAbs"}

    rows = []
    for p in periods:
        sf_path = os.path.join(run_dir, "archive_sf", f"posterior_sf_period{p}.nc")
        if not os.path.exists(sf_path):
            continue

        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        prior_ds = get_period_mean_emissions(prior_cache_path, p, periods_csv_path)
        scale_ds = xr.load_dataset(sf_path)
        posterior_ds = get_posterior_emissions(prior_ds, scale_ds, species)

        near_prior = prior_ds.sel(lat=lat, lon=lon, method="nearest")
        near_posterior = posterior_ds.sel(lat=lat, lon=lon, method="nearest")
        area_m2 = float(near_prior["AREA"].values)

        sector_vars = [
            v for v in prior_ds.data_vars if v.startswith(prefix) and v not in exclude
        ]
        for v in sector_vars:
            sector = v[len(prefix):]
            rows.append(
                {
                    "period": p,
                    "start": start,
                    "end": end,
                    "date": midpoint,
                    "sector": sector,
                    "prior_emis_kg_m2_s": float(near_prior[v].values),
                    "posterior_emis_kg_m2_s": float(near_posterior[v].values),
                    "area_m2": area_m2,
                }
            )

    return pd.DataFrame(rows).sort_values(["period", "sector"]).reset_index(drop=True)


def compute_annual_totals(
    df, year, value_cols=("prior_emis_kg_m2_s", "posterior_emis_kg_m2_s"),
    area_col="area_m2", group_col=None,
):
    """
    Time-weight each period's per-area emission rate(s) in df by that
    period's exact overlap (in seconds) with calendar year `year`, multiply
    by the grid cell's area, and sum to an annual mass total -- turns a
    stack of period-average rates (kg/m2/s) into "total kg emitted at this
    site during `year`."

    df must have "start"/"end" period-boundary columns (as returned by
    load_site_emissions_timeseries / load_site_sector_emissions_timeseries)
    and area_col. A period that only partially overlaps `year` (e.g. a
    weekly period spanning the Dec 31/Jan 1 boundary) is prorated by its
    actual overlap in seconds, not double-counted or dropped entirely.

    If group_col is given (e.g. "sector", when df comes from
    load_site_sector_emissions_timeseries), totals are computed separately
    per group and returned as a DataFrame with one row per group and
    "{col}_kg"/"{col}_Tg" columns for each of value_cols; otherwise a flat
    dict of {col: {"kg": ..., "Tg": ...}} is returned for the whole df.
    """
    year_start = pd.Timestamp(f"{year}-01-01")
    year_end = pd.Timestamp(f"{year + 1}-01-01")

    d = df.copy()
    overlap_start = d["start"].where(d["start"] >= year_start, year_start)
    overlap_end = d["end"].where(d["end"] <= year_end, year_end)
    overlap_seconds = (overlap_end - overlap_start).dt.total_seconds().clip(lower=0)
    d["_overlap_seconds"] = overlap_seconds

    def _totals(sub):
        out = {}
        for col in value_cols:
            out[col] = float((sub[col] * sub[area_col] * sub["_overlap_seconds"]).sum())
        return out

    if group_col:
        rows = []
        for key, sub in d.groupby(group_col):
            row = {group_col: key}
            for col, kg in _totals(sub).items():
                short = col.replace("_emis_kg_m2_s", "").replace("_kg_m2_s", "")
                row[f"{short}_kg"] = kg
                row[f"{short}_Tg"] = kg / 1e9
            rows.append(row)
        return pd.DataFrame(rows)

    totals = _totals(d)
    return {col: {"kg": kg, "Tg": kg / 1e9} for col, kg in totals.items()}


def plot_sector_annual_totals(site_name, annual_sector_df, year, unit="Tg", save_path=None):
    """
    Grouped horizontal bar chart of prior vs posterior annual totals by
    sector for one site/year, from
    compute_annual_totals(sector_df, year, group_col="sector"). Sectors are
    sorted by posterior magnitude, largest at top.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    df = annual_sector_df.sort_values(f"posterior_{unit}", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.6 * len(df) + 1)))
    ax.barh(y - height / 2, df[f"prior_{unit}"], height=height, label="Prior", color="tab:blue")
    ax.barh(y + height / 2, df[f"posterior_{unit}"], height=height, label="Posterior", color="tab:red")
    ax.set_yticks(y)
    ax.set_yticklabels(df["sector"], fontsize=TICK_FONTSIZE)
    ax.set_xlabel(f"CH4 emissions ({unit}/yr)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(f"{site_name} -- {year} annual emissions by sector", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=LEGEND_FONTSIZE)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax.axvline(0, color="black", lw=0.8)
    ax.tick_params(axis="x", labelsize=TICK_FONTSIZE)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def compute_footprint_color_range(ds, pct=99.5, floor_ratio=1e-4, mask_buffer=True):
    """
    Shared vmin/vmax across every period in a load_or_build_site_footprint dataset,
    for a consistent log color scale across a multi-period animation. vmax is the
    pct-th percentile of all positive values across all periods; vmin = vmax *
    floor_ratio (cells below this are effectively "no meaningful influence" and read
    as transparent/background on a log scale anyway).

    mask_buffer=True (default, matching plot_footprint_map/animate_site_footprint's
    own default) excludes buffer-region cells from the percentile calculation, via
    ds["is_buffer"] if present -- so the color scale reflects the ROI's own dynamic
    range rather than being skewed by the buffer's much-larger-area aggregated cells
    (see load_site_jacobian_footprint's docstring for why those aren't comparable).
    """
    import numpy as np

    vals_da = ds["jacobian_ppb_per_unit_sf"]
    if mask_buffer and "is_buffer" in ds:
        vals_da = vals_da.where(~ds["is_buffer"])
    vals = vals_da.values
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return 1e-4, 1.0
    vmax = float(np.percentile(vals, pct))
    return vmax * floor_ratio, vmax


def compute_footprint_extent(ds, pad_deg=0.5, roi_only=True, var_name="jacobian_ppb_per_unit_sf"):
    """
    Bounding box (lon_min, lon_max, lat_min, lat_max) tightly wrapping the cells
    that actually have data in a load_or_build_site_footprint-shaped dataset
    (period, lat, lon), padded by pad_deg on each side -- for zooming
    plot_footprint_map/plot_footprint_grid/animate_site_footprint (or
    plot_ak_row_map/plot_ak_row_grid, via var_name="ak_row_at_site") in on the
    informative part of the domain instead of plotting the whole state
    vector's lat/lon rectangle.

    var_name selects which data variable to check for validity -- defaults to
    the Jacobian footprint's own variable name for backward compatibility; any
    other (period, lat, lon) dataset sharing this schema (e.g. load_or_build_
    site_ak_row's output) can reuse this by passing its own variable name.

    roi_only=True (default) excludes buffer cells from the box, matching
    mask_buffer's own default -- worth it because the buffer's large aggregated
    cells cover most of the domain's *area* despite being a small fraction of
    state vector *elements* (confirmed on a real run: buffer cells occupied
    ~82% of the valid grid area here), so including them barely shrinks the box
    versus not zooming at all. roi_only=False instead wraps every valid
    (non-NaN) cell, buffer included.

    Uses the first period with any finite value as the reference for which
    cells are "in the domain" (this is the same for every period -- it reflects
    StateVector.nc's own footprint, not that period's observations -- so any
    valid period works). Returns None if no period has any data at all.
    """
    import numpy as np

    roi_mask = (~ds["is_buffer"].values) if (roi_only and "is_buffer" in ds) else None

    for p in ds["period"].values:
        grid = ds[var_name].sel(period=p).values
        valid = np.isfinite(grid)
        if roi_mask is not None:
            valid = valid & roi_mask
        if valid.any():
            lats = ds["lat"].values[valid.any(axis=1)]
            lons = ds["lon"].values[valid.any(axis=0)]
            return (
                float(lons.min()) - pad_deg, float(lons.max()) + pad_deg,
                float(lats.min()) - pad_deg, float(lats.max()) + pad_deg,
            )
    return None


def plot_footprint_map(
    ds, period, site_name, lat, lon, ax=None, vmin=None, vmax=None,
    cmap="inferno", mask_buffer=True, zoom_to_data=True, extent=None, save_path=None,
):
    """
    Single-period map of the Jacobian "footprint" at one site: how much a unit
    (100%) emissions scale-factor change in each grid cell would move the site's
    simulated TROPOMI column that period -- from load_or_build_site_footprint /
    load_site_jacobian_footprint. Log color scale, since the site's own cell
    typically dominates by orders of magnitude over more distant cells.

    vmin/vmax, if not given, default to a floor / the 99.5th percentile of this
    single period's own values -- pass explicit values (e.g. from
    compute_footprint_color_range run once across all periods) to keep colors
    comparable across a multi-period figure or animation.

    mask_buffer=True (default) hides the buffer-region cells (ds["is_buffer"], if
    present) entirely -- those state vector elements each aggregate ~450-800 native
    pixels into one large-area block, so their K values aren't a fair per-cell
    comparison against the fine-resolution ROI (see load_site_jacobian_footprint's
    docstring). Pass False to show them anyway.

    zoom_to_data=True (default) crops the axes to compute_footprint_extent(ds)'s
    bounding box (ROI cells only, by default) instead of showing the state
    vector's full lat/lon rectangle -- on a real run, buffer cells covered ~82%
    of the valid grid *area* despite being a small fraction of state vector
    elements, so without this the actual ROI (the informative part) reads as a
    thin sliver surrounded by mostly white masked-buffer space. Pass an explicit
    extent=(lon_min, lon_max, lat_min, lat_max) (e.g. computed once via
    compute_footprint_extent and reused) to keep the crop identical across a
    multi-panel figure or animation without recomputing it per panel/frame; pass
    zoom_to_data=False for the old full-domain view.

    If this period had zero matched TROPOMI observations at the site
    (ds["n_obs"] == 0), draws a "no observation" placeholder instead of an empty or
    misleading map -- there is no Jacobian row to show that week.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    row = ds.sel(period=period)
    n_obs = int(row["n_obs"].values)
    date = pd.Timestamp(row["date"].values)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 7))
    else:
        fig = ax.figure

    title = f"{site_name} footprint -- {date:%b %d, %Y}"

    if n_obs == 0:
        ax.text(
            0.5, 0.5, "No TROPOMI observation\nat this site this period",
            ha="center", va="center", fontsize=AXIS_LABEL_FONTSIZE, color="dimgray",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        grid = row["jacobian_ppb_per_unit_sf"].values
        grid_pos = np.where(grid > 0, grid, np.nan)
        if mask_buffer and "is_buffer" in ds:
            grid_pos = np.where(row["is_buffer"].values, np.nan, grid_pos)
        this_vmax = vmax if vmax is not None else float(np.nanpercentile(grid_pos, 99.5))
        this_vmin = vmin if vmin is not None else this_vmax * 1e-4
        mesh = ax.pcolormesh(
            row["lon"], row["lat"], grid_pos,
            norm=LogNorm(vmin=this_vmin, vmax=this_vmax), cmap=cmap, shading="auto",
        )
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.set_label("ppb per unit (100%) scale-factor change", fontsize=AXIS_LABEL_FONTSIZE - 1)
        cbar.ax.tick_params(labelsize=TICK_FONTSIZE - 1)
        ax.plot(
            lon, lat, marker="*", markersize=16,
            color="cyan", markeredgecolor="black", markeredgewidth=0.8,
        )
        ax.set_xlabel("Longitude", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Latitude", fontsize=AXIS_LABEL_FONTSIZE)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        title += f"  (n_obs={n_obs})"

    ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")

    if extent is None and zoom_to_data:
        extent = compute_footprint_extent(ds)
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def animate_site_footprint(
    ds, site_name, lat, lon, save_path, fps=2, cmap="inferno", vmin=None, vmax=None,
    mask_buffer=True, zoom_to_data=True, extent=None,
):
    """
    Animate load_or_build_site_footprint's per-period maps into a GIF, one frame per
    Kalman period in period order, using a single fixed color scale across all frames
    (computed once via compute_footprint_color_range unless vmin/vmax are given
    explicitly) -- so frame-to-frame color differences reflect real magnitude change,
    not per-frame autoscaling. Periods with zero matched observations show a "no
    observation" placeholder frame rather than being skipped, so the animation's
    pacing still reflects real elapsed time (and the data-density gaps stay visible).

    mask_buffer=True (default) hides the buffer-region cells the same way
    plot_footprint_map does -- see that function's docstring for why.

    zoom_to_data=True (default) crops to compute_footprint_extent(ds) (computed once,
    reused for every frame) instead of the state vector's full lat/lon rectangle --
    see plot_footprint_map's docstring for why. Pass an explicit extent to reuse one
    computed elsewhere, or zoom_to_data=False for the old full-domain view.

    Requires Pillow (bundled with matplotlib in most environments) for GIF export.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.colors import LogNorm

    if vmin is None or vmax is None:
        auto_vmin, auto_vmax = compute_footprint_color_range(ds, mask_buffer=mask_buffer)
        vmin = vmin if vmin is not None else auto_vmin
        vmax = vmax if vmax is not None else auto_vmax

    periods = [int(p) for p in ds["period"].values]
    lon_coord, lat_coord = ds["lon"].values, ds["lat"].values
    buffer_mask = ds["is_buffer"].values if (mask_buffer and "is_buffer" in ds) else None

    first_valid = next(
        (p for p in periods if int(ds["n_obs"].sel(period=p).values) > 0), None
    )
    if first_valid is None:
        raise ValueError("No period in this dataset has any matched observations -- nothing to animate.")

    fig, ax = plt.subplots(figsize=(9, 7))
    seed_grid = ds["jacobian_ppb_per_unit_sf"].sel(period=first_valid).values
    seed_grid = np.where(seed_grid > 0, seed_grid, np.nan)
    if buffer_mask is not None:
        seed_grid = np.where(buffer_mask, np.nan, seed_grid)

    mesh = ax.pcolormesh(
        lon_coord, lat_coord, seed_grid,
        norm=LogNorm(vmin=vmin, vmax=vmax), cmap=cmap, shading="auto",
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("ppb per unit (100%) scale-factor change", fontsize=AXIS_LABEL_FONTSIZE - 1)
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE - 1)
    ax.plot(
        lon, lat, marker="*", markersize=16,
        color="cyan", markeredgecolor="black", markeredgewidth=0.8,
    )
    ax.set_xlabel("Longitude", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Latitude", fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    if extent is None and zoom_to_data:
        extent = compute_footprint_extent(ds)
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    title_obj = ax.set_title("", fontsize=TITLE_FONTSIZE, fontweight="bold")
    no_obs_text = ax.text(
        0.5, 0.5, "", ha="center", va="center", fontsize=AXIS_LABEL_FONTSIZE,
        color="dimgray", transform=ax.transAxes,
    )

    def draw(period):
        row = ds.sel(period=period)
        n_obs = int(row["n_obs"].values)
        date = pd.Timestamp(row["date"].values)
        if n_obs == 0:
            mesh.set_array(np.full(seed_grid.size, np.nan))
            no_obs_text.set_text("No TROPOMI observation\nat this site this period")
            title_obj.set_text(f"{site_name} footprint -- {date:%b %d, %Y}")
        else:
            grid = row["jacobian_ppb_per_unit_sf"].values
            grid_pos = np.where(grid > 0, grid, np.nan)
            if buffer_mask is not None:
                grid_pos = np.where(buffer_mask, np.nan, grid_pos)
            mesh.set_array(grid_pos.ravel())
            no_obs_text.set_text("")
            title_obj.set_text(f"{site_name} footprint -- {date:%b %d, %Y}  (n_obs={n_obs})")
        return mesh, title_obj, no_obs_text

    anim = animation.FuncAnimation(fig, draw, frames=periods, interval=1000 / fps)
    anim.save(save_path, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return save_path


def plot_footprint_grid(
    ds, periods, site_name, lat, lon, cmap="inferno", mask_buffer=True,
    zoom_to_data=True, save_path=None,
):
    """
    Static grid of plot_footprint_map panels, one per period, on a shared color
    scale (via compute_footprint_color_range over just these periods) -- for a
    small handful of periods (e.g. the few weeks around one plume event) where a
    full animation is overkill and a side-by-side static comparison is more useful
    for spotting whether the influence pattern actually shifted.

    zoom_to_data=True (default) computes compute_footprint_extent(ds) once and
    applies the same crop to every panel (see plot_footprint_map's docstring for
    why this matters -- buffer cells otherwise dominate the plotted area). Pass
    False for the old full-domain view.

    Lays out periods left-to-right, top-to-bottom in roughly a square grid.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    periods = list(periods)
    n = len(periods)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    vmin, vmax = compute_footprint_color_range(ds.sel(period=periods), mask_buffer=mask_buffer)
    extent = compute_footprint_extent(ds) if zoom_to_data else None

    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 7 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax, p in zip(axes_flat, periods):
        plot_footprint_map(
            ds, p, site_name, lat, lon, ax=ax, vmin=vmin, vmax=vmax,
            cmap=cmap, mask_buffer=mask_buffer, zoom_to_data=zoom_to_data, extent=extent,
        )
    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# kg/m2/s -> kg/km2/hr: (1e6 m2/km2) * (3600 s/hr)
KG_M2_S_TO_KG_KM2_HR = 1e6 * 3600

# Font sizes shared by every plotting function in this module. Bumped up from
# matplotlib's ~10pt defaults -- a composite figure like plot_site_review's can run
# to 20+ inches tall (many stacked panels), and at default font sizes the text reads
# as illegibly tiny once the whole thing is displayed/screenshotted at normal zoom.
# These same sizes are used for the individual per-panel PNGs (see save_panels below)
# too, where they read very comfortably since those figures are much smaller.
TITLE_FONTSIZE = 18
AXIS_LABEL_FONTSIZE = 15
TICK_FONTSIZE = 13
LEGEND_FONTSIZE = 13


def _panel_emissions_pct(ax, emis_df, title=None):
    """Draw the per-area emissions rate (kg/km2/hr) panel onto ax."""
    prior_km2_hr = emis_df["prior_emis_kg_m2_s"] * KG_M2_S_TO_KG_KM2_HR
    posterior_km2_hr = emis_df["posterior_emis_kg_m2_s"] * KG_M2_S_TO_KG_KM2_HR

    ax.plot(
        emis_df["date"], prior_km2_hr, label="Prior",
        color="tab:blue", linestyle="--", marker="o", markersize=4, linewidth=1.5,
    )
    ax.plot(
        emis_df["date"], posterior_km2_hr, label="Posterior",
        color="tab:red", linestyle="-", marker="s", markersize=4, linewidth=1.5,
    )
    ax.fill_between(emis_df["date"], prior_km2_hr, posterior_km2_hr, color="gray", alpha=0.15)
    ax.set_ylabel("CH4 emissions\n(kg/km2/hr)", fontsize=AXIS_LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=LEGEND_FONTSIZE)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def _panel_emissions_abs(ax, emis_df):
    """Draw the absolute-mass emissions rate (kg/hr, this grid cell) panel onto ax."""
    if "area_m2" in emis_df.columns:
        prior_kg_hr = emis_df["prior_emis_kg_m2_s"] * emis_df["area_m2"] * 3600
        posterior_kg_hr = emis_df["posterior_emis_kg_m2_s"] * emis_df["area_m2"] * 3600

        ax.plot(
            emis_df["date"], prior_kg_hr, label="Prior",
            color="tab:blue", linestyle="--", marker="o", markersize=4, linewidth=1.5,
        )
        ax.plot(
            emis_df["date"], posterior_kg_hr, label="Posterior",
            color="tab:red", linestyle="-", marker="s", markersize=4, linewidth=1.5,
        )
        ax.fill_between(emis_df["date"], prior_kg_hr, posterior_kg_hr, color="gray", alpha=0.15)
        ax.set_ylabel("CH4 emissions (kg/hr)\n(this grid cell)", fontsize=AXIS_LABEL_FONTSIZE)
        ax.legend(loc="upper left", frameon=False, fontsize=LEGEND_FONTSIZE)
        ax.grid(True, linestyle="--", alpha=0.3)
    else:
        ax.text(
            0.5, 0.5, "area_m2 not available in emis_df",
            transform=ax.transAxes, ha="center", fontsize=AXIS_LABEL_FONTSIZE,
        )
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def _panel_concentration(ax, conc_prior, conc_posterior, conc_resample):
    """Draw the surface concentration (ppb) panel onto ax."""
    if conc_prior is not None:
        cp = conc_prior.resample(time=conc_resample).mean() if conc_resample else conc_prior
        ax.plot(cp.time, cp.values, label="Prior", color="tab:blue", linewidth=1.4)
    if conc_posterior is not None:
        cpo = conc_posterior.resample(time=conc_resample).mean() if conc_resample else conc_posterior
        ax.plot(cpo.time, cpo.values, label="Posterior", color="tab:red", linewidth=1.4)
    ax.set_ylabel("Surface CH4 (ppb)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.legend(loc="upper left", frameon=False, fontsize=LEGEND_FONTSIZE)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def _panel_ak(ax, ak_df):
    """
    Draw the averaging kernel sensitivity panel onto ax.

    Zoomed to the data's own range (plus a small margin, always including 0)
    rather than the theoretical [0, 1] AK bound -- real values here are
    typically small (order 0.01-0.07 on a real run), so the fixed [0, 1] view
    made period-to-period changes hard to see. Dashed line at exactly 0 (not
    the old dotted line at 0.5) since 0 -- no information content at all -- is
    the actually meaningful reference point.
    """
    import numpy as np

    ax.plot(
        ak_df["date"], ak_df["averaging_kernel"],
        color="tab:green", linestyle="-", marker="d", markersize=4, linewidth=1.5,
    )
    ax.axhline(0, color="black", lw=0.8, alpha=0.4, linestyle="--")
    ax.set_ylabel("Averaging kernel\nsensitivity (diagonal)", fontsize=AXIS_LABEL_FONTSIZE)

    vals = ak_df["averaging_kernel"]
    lo, hi = min(0.0, float(vals.min())), float(vals.max())
    pad = max((hi - lo) * 0.1, 1e-3)
    ax.set_ylim(lo - pad, hi + pad)

    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def _panel_obs(ax, obs_df):
    """Draw the TROPOMI superobservation-density panel onto ax."""
    bar_width = 3.0  # days; periods are typically weekly, so this stays visually distinct
    bars = ax.bar(
        obs_df["date"], obs_df["n_superobs"],
        width=bar_width, color="tab:orange", alpha=0.85,
    )
    # annotate each bar with the underlying raw sounding count (n_raw_soundings) --
    # each superobs (bar height) is an area-overlap-weighted average of these raw
    # TROPOMI pixels, and invert.py uses this count to scale down that superobs's
    # error variance (more raw pixels averaged in -> more precise -> more weight in
    # the inversion), so it's a second axis of "how much observational information"
    # that the bar height alone doesn't capture
    if "n_raw_soundings" in obs_df.columns:
        label_fontsize = 7 if len(obs_df) > 40 else 9
        y_span = max(float(obs_df["n_superobs"].max()), 1.0)
        for bar, n_raw in zip(bars, obs_df["n_raw_soundings"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02 * y_span,
                f"{n_raw:.1f}",
                ha="center", va="bottom", fontsize=label_fontsize,
                color="dimgray", rotation=90,
            )
        ax.set_ylim(top=y_span * 1.35)  # headroom for the rotated labels
    n_zero = int((obs_df["n_superobs"] == 0).sum())
    if n_zero:
        ax.text(
            0.01, 0.92, f"{n_zero} period(s) with zero observations",
            transform=ax.transAxes, fontsize=AXIS_LABEL_FONTSIZE - 2, color="dimgray", va="top",
        )
    ax.set_ylabel("TROPOMI superobs\nin this grid cell", fontsize=AXIS_LABEL_FONTSIZE)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def plot_site_review(
    site_name, lat, lon, emis_df, conc_prior=None, conc_posterior=None,
    ak_df=None, obs_df=None, conc_resample="1D", save_path=None, save_panels=False,
):
    """
    Review figure for one site, sharing a date axis:
    1. Prior/posterior emissions, per-area rate (kg/km2/hr)
    2. Prior/posterior emissions, absolute rate for this one grid cell
       (kg/hr = kg/km2/hr rate * emis_df["area_m2"] converted to km2) --
       requires emis_df to have an "area_m2" column (from
       load_site_emissions_timeseries).
    3. Prior/posterior surface concentration (ppb)
    4. Averaging kernel sensitivity (diagonal of A) at this grid cell, one
       value per period -- only drawn if ak_df is given (from
       load_site_averaging_kernel_timeseries). Values close to 1 mean the
       posterior at this cell is driven mostly by observations; values
       close to 0 mean it's still dominated by the prior.
    5. Blended-TROPOMI superobservation count landing in this grid cell, one
       bar per period -- only drawn if obs_df is given (from
       load_site_obs_density_timeseries). Each bar is annotated with the
       underlying raw sounding count (n_raw_soundings) for that period: bar
       height is the number of independent per-orbit-pass observations
       feeding the inversion for this cell, while the annotation is how many
       raw TROPOMI pixels were averaged into those observations -- invert.py
       uses the latter to scale down each superobservation's error variance,
       so more raw pixels per superobs means each of those bars carries more
       weight even at the same bar height. Useful side-by-side with panel 4:
       periods with zero observations here but a still-nonzero AK value
       indicate the Kalman nudging (not a direct local observation) is
       driving that period's change, while low AK alongside low/zero obs
       counts points to a data-density-limited cell rather than a
       clustering or regularization issue.

    conc_prior/conc_posterior are optional -- pass None for whichever
    isn't available (e.g. prior concentration for a period that's been
    cleaned up) and that line is simply omitted.

    conc_resample controls the resampling applied to the (typically
    hourly) concentration series before plotting -- at multi-month spans
    hourly data is too dense to read; pass None to disable and plot the
    raw series as-is.

    save_panels, if True, additionally saves each panel as its own
    standalone PNG (own x-axis with full date labels, same large fonts as
    the composite) -- much easier to open/screenshot/share one panel at a
    time than the full multi-panel composite, especially once 4-5 panels
    are stacked. Files land next to save_path (or in the current directory,
    named after site_name, if save_path isn't given), as
    "{stem}_panel1_emissions_area_rate.png", "..._panel2_emissions_absolute.png",
    etc. -- see _save_site_review_panels.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    n_periods = len(emis_df)
    width = max(12, min(22, 3 + 0.18 * n_periods))
    n_extra = (ak_df is not None) + (obs_df is not None)
    n_panels = 3 + n_extra
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(width, 11 + 3.5 * n_extra), sharex=True
    )
    axes = axes if n_panels > 1 else [axes]
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    next_idx = 3
    ax4 = axes[next_idx] if ak_df is not None else None
    if ak_df is not None:
        next_idx += 1
    ax5 = axes[next_idx] if obs_df is not None else None

    _panel_emissions_pct(ax1, emis_df, title=f"{site_name} ({lat:.4f}, {lon:.4f})")
    _panel_emissions_abs(ax2, emis_df)
    _panel_concentration(ax3, conc_prior, conc_posterior, conc_resample)

    last_ax = ax3
    if ak_df is not None:
        _panel_ak(ax4, ak_df)
        last_ax = ax4
    if obs_df is not None:
        _panel_obs(ax5, obs_df)
        last_ax = ax5

    last_ax.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)
    last_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    last_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if save_panels:
        _save_site_review_panels(
            site_name, lat, lon, emis_df, conc_prior, conc_posterior,
            ak_df, obs_df, conc_resample, save_path,
        )

    return fig


def _save_site_review_panels(
    site_name, lat, lon, emis_df, conc_prior, conc_posterior,
    ak_df, obs_df, conc_resample, save_path,
):
    """
    Save each of plot_site_review's panels as its own standalone PNG (own
    x-axis, own date labels, same large fonts) -- called by
    plot_site_review(..., save_panels=True); see that docstring for the
    naming convention and rationale.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if save_path:
        panel_dir = os.path.dirname(save_path) or "."
        stem = os.path.splitext(os.path.basename(save_path))[0]
    else:
        panel_dir = "."
        stem = site_name.replace(" ", "_")
    os.makedirs(panel_dir, exist_ok=True)

    site_title = f"{site_name} ({lat:.4f}, {lon:.4f})"
    panels = [
        ("panel1_emissions_area_rate", f"{site_title} -- Emissions (kg/km2/hr)",
         lambda ax: _panel_emissions_pct(ax, emis_df)),
        ("panel2_emissions_absolute", f"{site_title} -- Emissions (kg/hr, this grid cell)",
         lambda ax: _panel_emissions_abs(ax, emis_df)),
        ("panel3_concentration", f"{site_title} -- Surface CH4",
         lambda ax: _panel_concentration(ax, conc_prior, conc_posterior, conc_resample)),
    ]
    if ak_df is not None:
        panels.append((
            "panel4_averaging_kernel", f"{site_title} -- Averaging Kernel Sensitivity",
            lambda ax: _panel_ak(ax, ak_df),
        ))
    if obs_df is not None:
        panels.append((
            "panel5_tropomi_obs_density", f"{site_title} -- TROPOMI Superobservations",
            lambda ax: _panel_obs(ax, obs_df),
        ))

    for suffix, title, draw_fn in panels:
        fig_p, ax_p = plt.subplots(figsize=(12, 5.5))
        draw_fn(ax_p)
        ax_p.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
        ax_p.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)
        ax_p.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig_p.autofmt_xdate()
        fig_p.tight_layout()
        panel_path = os.path.join(panel_dir, f"{stem}_{suffix}.png")
        fig_p.savefig(panel_path, dpi=200, bbox_inches="tight")
        plt.close(fig_p)
        print(f"Saved: {panel_path}")


def compare_timeseries(series_a, series_b, resample="1D"):
    """
    Align two xr.DataArray time series (e.g. the same site/species at two
    different resolutions) on their overlapping time range and compute
    summary comparison stats.

    Returns a dict with n_points, mean_a, mean_b, mean_of_both (the simple
    average of mean_a and mean_b -- only a meaningful "combined" estimate if
    the two series represent the same physical area/quantity), mean_bias
    (b - a), rmse, and the Pearson correlation coefficient, plus the two
    aligned+resampled series (so the caller doesn't have to redo the
    alignment for plotting).
    """
    import numpy as np

    a = series_a.resample(time=resample).mean() if resample else series_a
    b = series_b.resample(time=resample).mean() if resample else series_b
    a, b = xr.align(a, b, join="inner")

    diff = b.values - a.values
    valid = ~(pd.isna(a.values) | pd.isna(b.values))

    mean_a = float(np.nanmean(a.values))
    mean_b = float(np.nanmean(b.values))

    stats = {
        "n_points": int(valid.sum()),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_of_both": (mean_a + mean_b) / 2,
        "mean_bias": float(np.nanmean(diff)),
        "rmse": float(np.sqrt(np.nanmean(diff[valid] ** 2))) if valid.any() else float("nan"),
        "correlation": float(np.corrcoef(a.values[valid], b.values[valid])[0, 1]) if valid.sum() > 1 else float("nan"),
    }
    return stats, a, b


def plot_resolution_comparison(
    site_name, lat, lon, series_a, label_a, series_b, label_b,
    ylabel="Surface CH4 (ppb)", resample="1D", box_half_width_deg=None, save_path=None,
):
    """
    Two-panel comparison figure for one site: both series overlaid on top,
    their difference (b - a) below, plus printed summary stats. Built for
    comparing the same site/species across two different standalone runs
    (e.g. two different resolutions), but generic to any two time series.

    box_half_width_deg, if given (i.e. this is an area-averaged comparison,
    not a single nearest-pixel one), is shown in the title so figures from
    different box sizes are distinguishable at a glance.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    stats, a, b = compare_timeseries(series_a, series_b, resample=resample)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, height_ratios=[2, 1])

    ax1.plot(a.time, a.values, label=label_a, color="tab:blue", linewidth=1.4)
    ax1.plot(b.time, b.values, label=label_b, color="tab:red", linewidth=1.4)
    ax1.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONTSIZE)
    title = f"{site_name} ({lat:.4f}, {lon:.4f})"
    if box_half_width_deg is not None:
        title += f" -- +/-{box_half_width_deg} deg box avg"
    ax1.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax1.legend(loc="upper left", frameon=False, fontsize=LEGEND_FONTSIZE)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    diff = b.values - a.values
    ax2.plot(a.time, diff, color="tab:purple", linewidth=1.2)
    ax2.axhline(0, color="black", lw=0.8, alpha=0.6)
    ax2.fill_between(a.time, diff, 0, color="tab:purple", alpha=0.15)
    ax2.set_ylabel(f"{label_b} - {label_a}", fontsize=AXIS_LABEL_FONTSIZE)
    ax2.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    stats_text = (
        f"n={stats['n_points']}  mean {label_a}={stats['mean_a']:.2f}  "
        f"mean {label_b}={stats['mean_b']:.2f}  combined mean={stats['mean_of_both']:.2f}\n"
        f"bias={stats['mean_bias']:.2f}  RMSE={stats['rmse']:.2f}  r={stats['correlation']:.3f}"
    )
    ax2.text(
        0.99, 0.05, stats_text, transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=TICK_FONTSIZE, color="dimgray",
    )

    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig, stats


def export_site_timeseries(site_name, save_dir, metadata=None, **series):
    """
    Save named concentration time series for one site to disk, both as
    individual CSVs (easy to open in Excel/Panoply-adjacent tools or hand
    off to someone else) and as one combined NetCDF (outer-joined on time,
    so series with different date ranges/gaps don't lose data -- matches
    the to_csv/to_netcdf export pattern used in the v2.2 custom notebooks).

    Usage: export_site_timeseries(
        "Simi Valley", save_dir,
        metadata={"source_project_dir": REPO_ROOT, "imi_run_dir": IMI_RUN_DIR, ...},
        conc_025=conc_025, conc_0125=conc_0125,
        conc_025_area=conc_025_area, conc_0125_area=conc_0125_area,
    )
    Any xr.DataArray (indexed by `time`) or pd.DataFrame (with a `date`/
    `time` column) can be passed; None values are skipped.

    metadata, if given, is a flat dict of strings (e.g. the project directory,
    run name/paths, lat/lon, export timestamp) written as global attributes
    on the combined NetCDF, so the file is self-describing about where it
    came from -- useful once you're no longer sitting next to the HPC data
    it was pulled from. Also written as a one-row CSV alongside the others.

    Returns the path to the combined NetCDF.
    """
    import datetime

    os.makedirs(save_dir, exist_ok=True)
    safe_name = site_name.replace(" ", "_")

    full_metadata = {"site_name": site_name, "exported_at": datetime.datetime.now().isoformat()}
    if metadata:
        full_metadata.update({k: str(v) for k, v in metadata.items()})

    das = {}
    for label, obj in series.items():
        if obj is None:
            continue
        if isinstance(obj, pd.DataFrame):
            csv_path = os.path.join(save_dir, f"{safe_name}_{label}.csv")
            obj.to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")
        else:
            csv_path = os.path.join(save_dir, f"{safe_name}_{label}.csv")
            obj.to_dataframe(name=label).reset_index().to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")
            das[label] = obj.rename(label)

    meta_csv_path = os.path.join(save_dir, f"{safe_name}_metadata.csv")
    pd.DataFrame([full_metadata]).to_csv(meta_csv_path, index=False)
    print(f"Saved: {meta_csv_path}")

    nc_path = None
    if das:
        combined = xr.merge(das.values(), join="outer")
        combined.attrs.update(full_metadata)
        nc_path = os.path.join(save_dir, f"{safe_name}_timeseries.nc")
        combined.to_netcdf(nc_path)
        print(f"Saved: {nc_path}")

    return nc_path


def load_or_build_site_data(
    site_name, lat, lon, run_dir, save_dir,
    prior_conc_dir=None, posterior_conc_dir=None, species="CH4", force_reload=False,
):
    """
    Fast-path loader for one site: if a complete cache from a previous
    export_site_timeseries() call already exists under save_dir (the
    emis_df/ak_df/obs_df CSVs plus the combined *_timeseries.nc), read that
    back instead of recomputing.

    This is what makes repeat notebook runs fast -- load_site_emissions_timeseries,
    load_site_averaging_kernel_timeseries, load_site_obs_density_timeseries, and
    load_surface_concentration_timeseries each scan/open hundreds of per-period
    files across the whole run directory; reading back a handful of small
    per-site CSVs/one NetCDF is close to instant by comparison. Only files
    scoped to this one site (SAVE_DIR/{site}_*.csv, {site}_timeseries.nc) are
    touched -- never the full run's raw per-period output, and never another
    site's cache.

    Pass force_reload=True to ignore any existing cache and recompute from
    the raw run output (e.g. once new Kalman periods have finished and you
    want this site's series extended) -- the cache is overwritten with the
    fresh result so the next load is fast again.

    Returns the same dict shape used by this notebook's site_data: keys
    "lat", "lon", "emis_df", "ak_df", "obs_df", "conc_prior", "conc_posterior".
    """
    safe_name = site_name.replace(" ", "_")
    emis_path = os.path.join(save_dir, f"{safe_name}_emis_df.csv")
    ak_path = os.path.join(save_dir, f"{safe_name}_ak_df.csv")
    obs_path = os.path.join(save_dir, f"{safe_name}_obs_df.csv")
    nc_path = os.path.join(save_dir, f"{safe_name}_timeseries.nc")
    cache_complete = all(os.path.exists(p) for p in (emis_path, ak_path, obs_path, nc_path))

    if cache_complete and not force_reload:
        print(f"[{site_name}] loading from cache in {save_dir}")
        date_cols = ["start", "end", "date"]
        emis_df = pd.read_csv(emis_path, parse_dates=date_cols)
        ak_df = pd.read_csv(ak_path, parse_dates=date_cols)
        obs_df = pd.read_csv(obs_path, parse_dates=date_cols)

        combined = xr.load_dataset(nc_path)
        conc_prior = combined["conc_prior"].dropna(dim="time") if "conc_prior" in combined else None
        conc_posterior = (
            combined["conc_posterior"].dropna(dim="time") if "conc_posterior" in combined else None
        )
    else:
        print(f"[{site_name}] no complete cache in {save_dir} (or force_reload=True) -- "
              f"computing from source, this can take a while")
        emis_df = load_site_emissions_timeseries(run_dir, lat, lon, species=species)
        ak_df = load_site_averaging_kernel_timeseries(run_dir, lat, lon)
        obs_df = load_site_obs_density_timeseries(run_dir, lat, lon)
        conc_posterior = (
            load_surface_concentration_timeseries(posterior_conc_dir, lat, lon, species=species)
            if posterior_conc_dir else None
        )
        conc_prior = (
            load_surface_concentration_timeseries(prior_conc_dir, lat, lon, species=species)
            if prior_conc_dir else None
        )

        export_site_timeseries(
            site_name, save_dir,
            metadata={
                "run_dir": run_dir,
                "prior_conc_dir": prior_conc_dir or "",
                "posterior_conc_dir": posterior_conc_dir or "",
                "species": species, "lat": lat, "lon": lon,
            },
            emis_df=emis_df, ak_df=ak_df, obs_df=obs_df,
            conc_prior=conc_prior, conc_posterior=conc_posterior,
        )
        print(f"[{site_name}] cached to {save_dir} for next time")

    return {
        "lat": lat, "lon": lon,
        "emis_df": emis_df, "ak_df": ak_df, "obs_df": obs_df,
        "conc_prior": conc_prior, "conc_posterior": conc_posterior,
    }


# =============================================================================
# Event zoom-in: hourly ground-level concentration + hourly high-res wind over
# a handful of consecutive Kalman periods (e.g. the weeks bracketing one plume
# detection). Both pull from data that already exists on disk for every
# completed period/date -- no jacobian/posterior rerun needed:
#   - hourly SpeciesConc: kf_inversions/period{N}/data_geoschem{,_posterior},
#     extracted once per period by setup_gc_cache.py before CleanUpJacobianRuns
#     ever runs, so it survives regardless of that cleanup (see CLAUDE.md,
#     "jacobian_runs/ storage accumulation" section).
#   - hourly wind: the raw archived GEOS_FP_DerivedWinds ExtData, independent of
#     any run's own output.
# =============================================================================

def load_multi_period_surface_concentration(
    run_dir, periods, lat, lon, species="CH4",
    fixed_prior_dir=None, start_date=None, end_date=None,
):
    """
    Concatenate load_surface_concentration_timeseries (hourly, ground-level i.e.
    lev=0) across several consecutive Kalman periods' data_geoschem (KF prior/base
    run) and data_geoschem_posterior (posterior run) directories, into one
    continuous hourly time series spanning all of them.

    periods should be consecutive (e.g. [53, 54, 55, 56]) for the result to read
    as one continuous timeline; gaps between non-adjacent periods are not filled.

    The "prior" column here (from data_geoschem) is the Kalman filter's *rolling*
    prior -- real emissions scaled by that period's current-best-guess scale
    factors (see landfill_plume_202508.ipynb / landfill_zoomin_TEMPLATE.ipynb's
    intro for the full explanation) -- labeled {species}_kf_prior_ppb to make
    that explicit and avoid confusion with the fixed original prior below.

    fixed_prior_dir, if given (e.g. site_timeseries_review.ipynb's
    PRIOR_CONC_DIR -- a standalone run with the *original*, never-updated prior
    emissions), additionally loads that as {species}_prior_ppb over
    [start_date, end_date] (falls back to the KF prior/posterior series' own
    min/max time if not given) -- letting both prior baselines be compared
    against posterior side by side, and against each other.

    Returns a DataFrame with columns: time, {species}_kf_prior_ppb,
    {species}_posterior_ppb, and (if fixed_prior_dir given) {species}_prior_ppb
    -- sorted by time, duplicate timestamps at period boundaries dropped (keep
    first).
    """
    kf_prior_das, post_das = [], []
    for p in periods:
        period_dir = os.path.join(run_dir, "kf_inversions", f"period{p}")
        kf_prior_da = load_surface_concentration_timeseries(
            os.path.join(period_dir, "data_geoschem"), lat, lon, species=species
        )
        post_da = load_surface_concentration_timeseries(
            os.path.join(period_dir, "data_geoschem_posterior"), lat, lon, species=species
        )
        if kf_prior_da is not None:
            kf_prior_das.append(kf_prior_da)
        if post_da is not None:
            post_das.append(post_da)

    def _to_series(das, col):
        if not das:
            return pd.DataFrame(columns=["time", col])
        combined = xr.concat(das, dim="time").drop_duplicates(dim="time", keep="first")
        combined = combined.sortby("time")
        return pd.DataFrame({"time": combined["time"].values, col: combined.values})

    kf_prior_df = _to_series(kf_prior_das, f"{species}_kf_prior_ppb")
    post_df = _to_series(post_das, f"{species}_posterior_ppb")

    df = pd.merge(kf_prior_df, post_df, on="time", how="outer")

    if fixed_prior_dir:
        if start_date is None or end_date is None:
            all_times = df["time"].dropna()
            start_date = start_date or all_times.min()
            end_date = end_date or all_times.max()
        fixed_da = load_surface_concentration_timeseries(
            fixed_prior_dir, lat, lon, species=species, start_date=start_date, end_date=end_date,
        )
        if fixed_da is not None:
            fixed_da = fixed_da.drop_duplicates(dim="time", keep="first").sortby("time")
            fixed_df = pd.DataFrame(
                {"time": fixed_da["time"].values, f"{species}_prior_ppb": fixed_da.values}
            )
            df = pd.merge(df, fixed_df, on="time", how="outer")

    return df.sort_values("time").reset_index(drop=True)


def load_or_build_multi_period_concentration(
    site_name, run_dir, periods, lat, lon, save_dir, species="CH4",
    fixed_prior_dir=None, start_date=None, end_date=None, force_reload=False,
):
    """
    Cached wrapper around load_multi_period_surface_concentration.
    SAVE_DIR/{site}_hourly_conc_p{first}-{last}.csv.

    If fixed_prior_dir is given but an existing cache doesn't have the
    {species}_prior_ppb column (e.g. it was built before fixed_prior_dir support
    existed), automatically recomputes regardless of force_reload -- avoids a
    silently-stale cache after this schema change.
    """
    safe_name = site_name.replace(" ", "_")
    periods = sorted(periods)
    cache_path = os.path.join(
        save_dir, f"{safe_name}_hourly_conc_p{periods[0]}-{periods[-1]}.csv"
    )

    if os.path.exists(cache_path) and not force_reload:
        cached = pd.read_csv(cache_path, parse_dates=["time"])
        if fixed_prior_dir is None or f"{species}_prior_ppb" in cached.columns:
            print(f"[{site_name}] loading hourly concentration cache: {cache_path}")
            return cached
        print(f"[{site_name}] cache at {cache_path} predates fixed_prior_dir support -- recomputing")

    print(f"[{site_name}] computing hourly concentration for periods {periods} from source...")
    df = load_multi_period_surface_concentration(
        run_dir, periods, lat, lon, species=species,
        fixed_prior_dir=fixed_prior_dir, start_date=start_date, end_date=end_date,
    )
    os.makedirs(save_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"[{site_name}] cached to {cache_path}")
    return df


def load_hourly_derived_wind(ext_data_dir, start_date, end_date, lat, lon):
    """
    Hourly wind (speed + meteorological "from" direction) at the grid cell nearest
    (lat, lon), from the native-resolution GEOS_FP_DerivedWinds archive's daily
    A1dyn files (UA/VA, hourly, 72 levels) -- the actual wind GEOS-Chem's own
    transport used in this run (see CLAUDE.md, "Which meteorology actually drives
    transport in a nested 0.125x0.15625 run"), not the coarser weekly-mean
    Met_U10M/V10M diagnostic used by load_site_wind_timeseries.

    Uses the surface-most model level: the A1dyn file's own "lev" coordinate carries
    a CF positive="down" attribute, which would suggest the *last* index (72) is
    the ground -- but the actual vertical profile contradicts that label: level 1
    has ~1 m/s wind (matching this site's known near-surface speeds), climbing
    through the free troposphere to a ~39 m/s jet-stream peak around level 60, i.e.
    level 1 is the surface and the "positive: down" attribute on this particular
    (non-GMAO-official, community-built) product is mislabeled. Verified directly
    against the data, not assumed -- see the level-profile check in this session's
    notes if this ever needs re-confirming.

    start_date/end_date: "YYYYMMDD" strings or anything pd.to_datetime accepts,
    inclusive of both ends.

    Returns a DataFrame with columns: date, u_ms, v_ms, wind_speed_ms,
    wind_dir_deg -- one row per hour, sorted by date. Skips any day whose file is
    missing rather than raising.
    """
    import numpy as np

    dates = pd.date_range(pd.to_datetime(start_date), pd.to_datetime(end_date), freq="D")
    rows = []
    for d in dates:
        fpath = os.path.join(
            ext_data_dir, f"Y{d.year:04d}", f"M{d.month:02d}", f"D{d.day:02d}",
            f"GEOS.fp.asm.A1dyn.0125x015625.NA.{d:%Y%m%d}.nc4",
        )
        if not os.path.exists(fpath):
            print(f"  (missing, skipped: {fpath})")
            continue
        ds = xr.open_dataset(fpath)
        near = ds[["UA", "VA"]].isel(lev=0).sel(lat=lat, lon=lon, method="nearest")
        u = near["UA"].values
        v = near["VA"].values
        speed = np.hypot(u, v)
        direction = (270 - np.degrees(np.arctan2(v, u))) % 360
        for t, u_i, v_i, s_i, dir_i in zip(near["time"].values, u, v, speed, direction):
            rows.append({
                "date": pd.Timestamp(t),
                "u_ms": float(u_i), "v_ms": float(v_i),
                "wind_speed_ms": float(s_i), "wind_dir_deg": float(dir_i),
            })
        ds.close()

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def load_or_build_hourly_wind(
    site_name, ext_data_dir, start_date, end_date, lat, lon, save_dir, force_reload=False
):
    """
    Cached wrapper around load_hourly_derived_wind.
    SAVE_DIR/{site}_hourly_wind_{start}-{end}.csv. Worth caching -- unlike the
    weekly StateMet files, this opens one ~3GB native-resolution file per day.
    """
    safe_name = site_name.replace(" ", "_")
    start_str = pd.to_datetime(start_date).strftime("%Y%m%d")
    end_str = pd.to_datetime(end_date).strftime("%Y%m%d")
    cache_path = os.path.join(
        save_dir, f"{safe_name}_hourly_wind_{start_str}-{end_str}.csv"
    )

    if os.path.exists(cache_path) and not force_reload:
        print(f"[{site_name}] loading hourly wind cache: {cache_path}")
        return pd.read_csv(cache_path, parse_dates=["date"])

    print(f"[{site_name}] computing hourly wind for {start_date}-{end_date} from source "
          f"(opens one native-resolution file per day, can take a few minutes)...")
    df = load_hourly_derived_wind(ext_data_dir, start_date, end_date, lat, lon)
    os.makedirs(save_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"[{site_name}] cached to {cache_path}")
    return df


def load_site_column_comparison(run_dir, lat, lon, periods=None):
    """
    For each blended-TROPOMI orbit file matched at the grid cell nearest
    (lat, lon) (same box-matching logic as load_site_jacobian_footprint /
    load_site_obs_density_timeseries), pull the raw TROPOMI observed column and
    GEOS-Chem's own averaging-kernel-smoothed simulated column -- the exact
    quantities invert.py itself compares, i.e. a genuine apples-to-apples
    column-vs-column check, unlike overlaying a raw column value on a
    ground-level (lev=0) time series.

    Both live in obs_GC (kf_inversions/period{N}/data_converted{,_posterior}/
    *_GCtoSatellite.pkl): column 0 is the TROPOMI observation, column 1 is the
    "virtual satellite column observation" -- confirmed directly in
    satellite_operator.py, this is GEOS-Chem's simulated column already run
    through the TROPOMI averaging-kernel operator, so no further AK weighting is
    needed here. data_converted's column 1 is for that period's prior/base
    (x=0000) run -- the same rolling "KF Prior" as load_multi_period_surface_
    concentration, not a fixed baseline; data_converted_posterior's is for the
    posterior run. If multiple TROPOMI soundings matched one orbit file's pass
    over the site, they're averaged (mirroring load_site_jacobian_footprint).

    Each row's time is the orbit file's own start/end timestamps' midpoint
    (parsed from its filename, e.g. ..._20250801T191231_20250801T205401_...) --
    per-orbit resolution (like the footprint maps' n_obs), not truly per-sounding,
    but far finer than the once-a-period cadence of load_site_jacobian_footprint's
    own aggregated view.

    Returns a DataFrame with columns: time, period, n_obs, tropomi_obs_ppb,
    sim_kf_prior_column_ppb, sim_posterior_column_ppb (NaN if no
    data_converted_posterior match for that orbit file) -- sorted by time.
    """
    import re
    import numpy as np

    state_vector_path = os.path.join(run_dir, "StateVector.nc")
    sv = xr.load_dataset(state_vector_path).squeeze()
    labels = sv["StateVector"]
    lat0 = float(labels.lat.sel(lat=lat, method="nearest").values)
    lon0 = float(labels.lon.sel(lon=lon, method="nearest").values)
    dlat = float(labels.lat[1] - labels.lat[0])
    dlon = float(labels.lon[1] - labels.lon[0])
    lat_lo, lat_hi = lat0 - dlat / 2, lat0 + dlat / 2
    lon_lo, lon_hi = lon0 - dlon / 2, lon0 + dlon / 2

    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_df = pd.read_csv(os.path.join(run_dir, "periods.csv"))
    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    time_re = re.compile(r"(\d{8}T\d{6})_(\d{8}T\d{6})")
    rows = []
    for p in periods:
        conv_dir = os.path.join(kf_dir, f"period{p}", "data_converted")
        conv_post_dir = os.path.join(kf_dir, f"period{p}", "data_converted_posterior")
        if not os.path.isdir(conv_dir):
            continue
        for f in sorted(glob.glob(os.path.join(conv_dir, "*.pkl"))):
            basename = os.path.basename(f)
            m = time_re.search(basename)
            if not m:
                continue
            t_start = pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S")
            t_end = pd.to_datetime(m.group(2), format="%Y%m%dT%H%M%S")

            with open(f, "rb") as fh:
                d = pickle.load(fh)
            obs_GC = d["obs_GC"]
            lon_v, lat_v = obs_GC[:, 2], obs_GC[:, 3]
            sel = (lat_v >= lat_lo) & (lat_v <= lat_hi) & (lon_v >= lon_lo) & (lon_v <= lon_hi)
            if not sel.any():
                continue

            sim_post = np.nan
            post_path = os.path.join(conv_post_dir, basename)
            if os.path.exists(post_path):
                with open(post_path, "rb") as fh:
                    d_post = pickle.load(fh)
                sim_post = float(np.mean(d_post["obs_GC"][sel, 1]))

            rows.append({
                "time": t_start + (t_end - t_start) / 2,
                "period": p, "n_obs": int(sel.sum()),
                "tropomi_obs_ppb": float(np.mean(obs_GC[sel, 0])),
                "sim_kf_prior_column_ppb": float(np.mean(obs_GC[sel, 1])),
                "sim_posterior_column_ppb": sim_post,
            })

    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def load_or_build_site_column_comparison(site_name, run_dir, lat, lon, save_dir, periods=None, force_reload=False):
    """
    Cached wrapper around load_site_column_comparison.
    periods=None (whole run) caches to SAVE_DIR/{site}_column_comparison.csv;
    an explicit periods list caches to a separate
    {site}_column_comparison_p{first}-{last}.csv, same convention as
    load_or_build_site_footprint.
    """
    safe_name = site_name.replace(" ", "_")
    if periods is None:
        cache_path = os.path.join(save_dir, f"{safe_name}_column_comparison.csv")
    else:
        periods = sorted(periods)
        cache_path = os.path.join(
            save_dir, f"{safe_name}_column_comparison_p{periods[0]}-{periods[-1]}.csv"
        )

    if os.path.exists(cache_path) and not force_reload:
        print(f"[{site_name}] loading column comparison cache: {cache_path}")
        return pd.read_csv(cache_path, parse_dates=["time"])

    print(f"[{site_name}] computing TROPOMI-vs-model column comparison from source...")
    df = load_site_column_comparison(run_dir, lat, lon, periods=periods)
    os.makedirs(save_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"[{site_name}] cached to {cache_path}")
    return df


def load_scale_factor_change(run_dir, period):
    """
    Load one Kalman period's prior/posterior scale factors --
    archive_sf/{prior,posterior}_sf_period{N}.nc -- onto the same (lat, lon)
    grid as StateVector.nc / load_or_build_site_footprint.

    Both prior_sf and posterior_sf are *cumulative, absolute* multipliers on
    the very first period's prior emissions -- confirmed in
    prepare_sf.py: only period 1's prior_sf is trivially 1 everywhere
    (initialized from unit_sf.nc); for period > 1, prepare_sf.py folds in
    every earlier period's posterior (with nudging back toward the original
    prior) into a running absolute scale factor, so a period's own prior_sf is
    generally *not* 1 and differs cell to cell depending on that cell's whole
    correction history so far.

    Because of that, the single-period correction this specific period's own
    inversion solved for is **sf_ratio = posterior_sf / prior_sf**, not
    posterior_sf - prior_sf -- confirmed exactly equal (both computed and spot
    checked numerically) to kf_inversions/period{N}/gridded_posterior.nc's own
    "ScaleFactor" field, since multiply_posteriors.py literally computes
    posterior_sf = prior_sf * that file's ScaleFactor. Two cells at very
    different baseline (prior_sf) levels can receive the same *relative*
    correction this period while showing very different raw differences, so
    sf_ratio (or its log) is the fair quantity to compare across cells --
    plot_scale_factor_change_map uses it by default.

    This is the *actual* per-cell inversion result for that period -- unlike a
    site's Jacobian footprint (which shows sensitivity, i.e. "how much would a
    unit change here move the site's column") or the plotted column time series
    (which shows the *outcome* at one site), this shows exactly where in the
    domain the solved scale factors actually moved, and by how much. Useful for
    diagnosing a specific period's mismatch: e.g. if a site's simulated column
    barely responded even though its own local scale factor increased, check
    whether the true "pull" landed on a different, e.g. upwind, cell instead --
    see landfill_plume_202508.ipynb's period 55 investigation for a worked
    example.

    Returns an xr.Dataset with data variables prior_sf, posterior_sf,
    sf_ratio (= posterior_sf / prior_sf, this period's actual multiplicative
    correction), and sf_change (= posterior_sf - prior_sf, kept for reference
    only -- see above for why it's not the recommended comparison), dims
    (lat, lon).
    """
    prior = xr.load_dataset(os.path.join(run_dir, "archive_sf", f"prior_sf_period{period}.nc"))["ScaleFactor"]
    post = xr.load_dataset(os.path.join(run_dir, "archive_sf", f"posterior_sf_period{period}.nc"))["ScaleFactor"]
    if "time" in prior.dims:
        prior = prior.isel(time=0, drop=True)
    if "time" in post.dims:
        post = post.isel(time=0, drop=True)

    return xr.Dataset({
        "prior_sf": prior, "posterior_sf": post,
        "sf_ratio": post / prior, "sf_change": post - prior,
    })


def load_ja_normalized_timeseries(run_dir, periods=None):
    """
    Per-period regularization diagnostic from kf_inversions/period{N}/inversion_result.nc:
    Ja_normalized (Ja/n) and gamma (the regularization weight actually used to produce that
    period's solution).

    Ja/n is NOT an observation-fit residual -- confirmed directly in invert.py:
    Ja_normalized = (xhat - x_a)^T Sa^-1 (xhat - x_a) / n, where n is the number of state
    vector elements. It's the prior/regularization term's own chi-square: how large the
    retrieved correction turned out to be, relative to what the declared PriorError (Sa) said
    a correction should cost.

    Ja/n ~= 1 means the correction size matches what PriorError predicted should be
    achievable. Ja/n >> 1 means the correction is larger than the stated prior uncertainty
    allows for -- Gamma too high or PriorError too tight. Ja/n << 1 means the correction is
    smaller than the prior uncertainty would permit -- the inversion isn't using the room
    it's been given to move away from the prior; Gamma too low or PriorError too wide.
    Ja/n increases monotonically with gamma for fixed Sa (verified empirically by
    reconstructing inv_Sa from a real run's stored S_post/KTinvSoK and resolving
    delta_optimized across a gamma sweep -- not just derived), so raising gamma is the direct
    lever to raise Ja/n toward 1, holding PriorError fixed. Same quantity
    kf_notebook_gamma1_sandbox.ipynb's own gamma-scan searches over multiple Gamma values per
    period to bring close to 1.0 -- a run with one fixed Gamma just has a single (gamma,
    Ja_normalized) pair per period instead of a whole curve, but it's the same file and field.

    gamma is read per period (not assumed constant from config) so this also works for a run
    whose own gamma varied period to period, not just one with a single fixed Gamma.

    Periods missing an inversion_result.nc are skipped. `periods`, if given, restricts to a
    specific list of period numbers; otherwise every period listed in run_dir/periods.csv is
    attempted. Uses a context-managed open (not load_dataset) since inversion_result.nc also
    holds several large (nvar, nvar) matrices (A, S_post, KTinvSoK) this function never touches.
    """
    kf_dir = os.path.join(run_dir, "kf_inversions")
    periods_csv_path = os.path.join(run_dir, "periods.csv")
    periods_df = pd.read_csv(periods_csv_path)

    if periods is None:
        periods = sorted(periods_df["period_number"].astype(int).tolist())

    rows = []
    for p in periods:
        ir_path = os.path.join(kf_dir, f"period{p}", "inversion_result.nc")
        if not os.path.exists(ir_path):
            continue

        prow = periods_df[periods_df["period_number"].astype(int) == p].iloc[0]
        start = pd.to_datetime(str(prow["Starts"]), format="%Y%m%d")
        end = pd.to_datetime(str(prow["Ends"]), format="%Y%m%d")
        midpoint = start + (end - start) / 2

        with xr.open_dataset(ir_path) as ds:
            ja_normalized = float(ds["Ja_normalized"].values)
            gamma = float(ds["gamma"].values)

        rows.append({
            "period": p, "start": start, "end": end, "date": midpoint,
            "ja_normalized": ja_normalized, "gamma": gamma,
        })

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def plot_scale_factor_change_map(
    sf_ds, period, site_name, lat, lon, footprint_row=None, extent=None,
    vabs=None, cmap="RdBu_r", mask_buffer=True, is_buffer=None, save_path=None,
):
    """
    Diverging map of one period's own multiplicative scale-factor correction
    (load_scale_factor_change's sf_ratio = posterior_sf / prior_sf, plotted as
    log2 for a symmetric scale) -- where the inversion's correction actually
    landed spatially, as opposed to where a site's own column *sensitivity* is
    (that's the Jacobian footprint, see plot_footprint_map) or what a site's own
    local scale factor did (a single number, see load_scale_factor_change's
    docstring for how to pull just that).

    Plots log2(sf_ratio), not the raw ratio or posterior-minus-prior
    difference: scale factors are multiplicative, and prior_sf itself is a
    cumulative, cell-specific absolute multiplier by this point in a Kalman
    run (see load_scale_factor_change's docstring), so a raw difference would
    conflate "how far this cell has already drifted from the original prior"
    with "what this period's own inversion actually did to it." log2 makes the
    scale symmetric: 0 = no change, +1 = doubled, -1 = halved.

    Blue = scale factor decreased this period, red = increased.
    vabs, if not given, defaults to the 99th percentile of |log2(sf_ratio)|
    (masked the same way as mask_buffer, if applicable) -- pass an explicit
    value to keep the color scale comparable across multiple periods' maps.

    footprint_row, if given (e.g. footprint_ds.sel(period=period) from
    load_or_build_site_footprint), overlays the site's own Jacobian footprint
    for this period as light contour lines -- so it's visually clear whether a
    region that moved is actually inside the site's column-sensitivity
    footprint (i.e. mechanistically capable of explaining that column's
    behavior) or unrelated to it.

    mask_buffer=True (default) hides buffer cells the same way
    plot_footprint_map does; pass is_buffer (e.g. footprint_ds["is_buffer"]) if
    sf_ds itself doesn't carry it. extent, if given, crops the axes the same way
    plot_footprint_map's zoom_to_data does (pass compute_footprint_extent's
    output directly for a matching crop across a related figure).

    Drawn on a cartopy PlateCarree axis with state/coastline outlines (same
    NaturalEarth 50m features as plot_field in src/inversion_scripts/utils.py)
    so the scale-factor contours have geographic context instead of floating
    over blank lon/lat axes -- this is what actually shows California's
    outline for a CA site rather than any CA-specific logic.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    with np.errstate(invalid="ignore", divide="ignore"):
        log_ratio = np.log2(sf_ds["sf_ratio"])
    buf = is_buffer if is_buffer is not None else sf_ds.get("is_buffer")
    vals_for_range = log_ratio.where(~buf) if (mask_buffer and buf is not None) else log_ratio

    if vabs is None:
        vabs = float(np.nanpercentile(np.abs(vals_for_range.values), 99))
        vabs = max(vabs, 1e-6)

    plot_vals = log_ratio.where(~buf) if (mask_buffer and buf is not None) else log_ratio

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    # State/coastline context (same NaturalEarth features plot_field uses
    # elsewhere in the codebase) -- without this the scale-factor contours
    # float over blank lon/lat axes with no geographic reference.
    states_provinces_50m = cfeature.NaturalEarthFeature(
        "cultural", "admin_1_states_provinces_lines", "50m"
    )
    ax.add_feature(cfeature.BORDERS, facecolor="none")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", "50m"), facecolor="none", edgecolor="black")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", "50m"), facecolor="none", edgecolor="black")
    ax.add_feature(states_provinces_50m, facecolor="none", edgecolor="black")

    mesh = ax.pcolormesh(
        log_ratio["lon"], log_ratio["lat"], plot_vals.values,
        cmap=cmap, vmin=-vabs, vmax=vabs, shading="auto",
        transform=ccrs.PlateCarree(),
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(
        "log2(Posterior / Prior scale factor)\n[0 = no change, +1 = doubled, -1 = halved]",
        fontsize=AXIS_LABEL_FONTSIZE - 1,
    )
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE - 1)

    if footprint_row is not None:
        grid = footprint_row["jacobian_ppb_per_unit_sf"].values
        grid_pos = np.where(grid > 0, grid, np.nan)
        if grid_pos.size and np.isfinite(grid_pos).any():
            levels = np.nanpercentile(grid_pos[np.isfinite(grid_pos)], [50, 80, 95])
            ax.contour(
                footprint_row["lon"], footprint_row["lat"], grid_pos,
                levels=sorted(set(levels)), colors="black", linewidths=0.8, alpha=0.6,
                transform=ccrs.PlateCarree(),
            )

    ax.plot(
        lon, lat, marker="*", markersize=16,
        color="cyan", markeredgecolor="black", markeredgewidth=0.8,
        transform=ccrs.PlateCarree(),
    )

    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, alpha=0)
    gl.right_labels = False
    gl.top_labels = False
    gl.xlabel_style = {"size": TICK_FONTSIZE}
    gl.ylabel_style = {"size": TICK_FONTSIZE}

    ax.set_title(
        f"{site_name} region -- period {period} scale-factor correction (posterior / prior)",
        fontsize=TITLE_FONTSIZE, fontweight="bold",
    )

    if extent is not None:
        ax.set_extent([extent[0], extent[1], extent[2], extent[3]], crs=ccrs.PlateCarree())

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig, ax


def plot_zoomin_timeseries(
    conc_df, wind_df, site_name, species="CH4", event_date=None, event_label="Plume detected",
    column_df=None, save_path=None,
):
    """
    Hourly zoom-in time series for one event window: ground-level concentration,
    wind speed, wind direction -- from load_multi_period_surface_concentration/
    load_hourly_derived_wind -- plus, if column_df is given, a fourth panel
    comparing TROPOMI's observed column against GEOS-Chem's own
    averaging-kernel-smoothed simulated column (from
    load_site_column_comparison/load_or_build_site_column_comparison). If
    event_date is given, draws a vertical dashed line + label on every panel
    (e.g. the date a plume was visually detected), so the concentration, wind,
    and column context around that moment are all visible together.

    Concentration panel draws up to three lines, each only if its column is
    present in conc_df (so this works whether or not load_multi_period_surface_
    concentration was called with fixed_prior_dir):
      - {species}_prior_ppb ("Prior") -- the fixed, original prior emissions
        (e.g. site_timeseries_review.ipynb's PRIOR_CONC_DIR), never updated by
        the Kalman filter.
      - {species}_kf_prior_ppb ("KF Prior") -- the Kalman filter's rolling
        current-best-guess prior for each period (real emissions scaled by that
        period's carried-forward scale factors). Typically much closer to
        Posterior than the fixed Prior is, since it already reflects every
        earlier period's update -- see this notebook family's intro for why.
      - {species}_posterior_ppb ("Posterior").

    Column panel (only drawn if column_df is not None) plots TROPOMI's observed
    column and both AK-smoothed simulated columns as points at each orbit file's
    overpass time, on its own axis -- deliberately not sharing the ground-level
    panel's y-axis, since a column and a surface-level value aren't the same
    quantity (see load_site_column_comparison's docstring) and forcing them onto
    one axis would visually read as a mismatch that isn't a real problem. This
    panel is the actual apples-to-apples check: TROPOMI obs vs. the exact
    simulated quantity invert.py compares it against.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    n_panels = 4 if column_df is not None else 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(15, 11 + (3.5 if column_df is not None else 0)), sharex=True)
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    ax4 = axes[3] if column_df is not None else None

    prior_col = f"{species}_prior_ppb"
    kf_prior_col = f"{species}_kf_prior_ppb"
    post_col = f"{species}_posterior_ppb"
    if prior_col in conc_df:
        ax1.plot(conc_df["time"], conc_df[prior_col], color="tab:orange", linewidth=1.3,
                  alpha=0.9, label="Prior")
    if kf_prior_col in conc_df:
        ax1.plot(conc_df["time"], conc_df[kf_prior_col], color="tab:gray", linewidth=1.2,
                  alpha=0.8, label="KF Prior")
    if post_col in conc_df:
        ax1.plot(conc_df["time"], conc_df[post_col], color="tab:red", linewidth=1.4,
                  label="Posterior")
    ax1.set_ylabel(f"Ground-level {species} (ppb)", fontsize=AXIS_LABEL_FONTSIZE)
    ax1.set_title(f"{site_name} -- Hourly Zoom-In", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax1.legend(fontsize=LEGEND_FONTSIZE, frameon=False)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    ax2.plot(wind_df["date"], wind_df["wind_speed_ms"], color="tab:blue", linewidth=1.2)
    ax2.set_ylabel("Wind speed (m/s)", fontsize=AXIS_LABEL_FONTSIZE)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    ax3.plot(wind_df["date"], wind_df["wind_dir_deg"], color="tab:purple", marker=".",
              markersize=3, linestyle="None", alpha=0.6)
    ax3.set_ylim(0, 360)
    ax3.set_yticks([0, 90, 180, 270, 360])
    ax3.set_yticklabels(["N", "E", "S", "W", "N"])
    ax3.set_ylabel("Wind from", fontsize=AXIS_LABEL_FONTSIZE)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    last_ax = ax3
    if ax4 is not None:
        kf_col = "sim_kf_prior_column_ppb"
        post_col_name = "sim_posterior_column_ppb"
        ax4.plot(column_df["time"], column_df["tropomi_obs_ppb"], marker="o", markersize=7,
                  linestyle="None", color="black", label="TROPOMI obs")
        if kf_col in column_df:
            ax4.plot(column_df["time"], column_df[kf_col], marker="^", markersize=7,
                      linestyle="None", color="tab:gray", alpha=0.9, label="KF Prior (AK-smoothed)")
        if post_col_name in column_df:
            ax4.plot(column_df["time"], column_df[post_col_name], marker="v", markersize=7,
                      linestyle="None", color="tab:red", alpha=0.9, label="Posterior (AK-smoothed)")
        ax4.set_ylabel(f"{species} column (ppb)", fontsize=AXIS_LABEL_FONTSIZE)
        ax4.legend(fontsize=LEGEND_FONTSIZE, frameon=False)
        ax4.grid(True, linestyle="--", alpha=0.3)
        ax4.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        last_ax = ax4

    last_ax.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)

    if event_date is not None:
        ev = pd.to_datetime(event_date)
        for ax in axes:
            ax.axvline(ev, color="black", linestyle="--", linewidth=1.5, alpha=0.7)
        ax1.text(
            ev, ax1.get_ylim()[1], f"  {event_label}", va="top", ha="left",
            fontsize=LEGEND_FONTSIZE, fontweight="bold",
        )

    locator = mdates.AutoDateLocator()
    last_ax.xaxis.set_major_locator(locator)
    last_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def _kml_color(rgb_hex, alpha=255):
    """RRGGBB + alpha (0-255) -> KML's own aabbggrr hex color order."""
    r, g, b = rgb_hex[0:2], rgb_hex[2:4], rgb_hex[4:6]
    return f"{alpha:02x}{b}{g}{r}"


def _kml_pixel_placemark(name, style_id, lat_c, lon_c, dlat, dlon, description=""):
    lat_lo, lat_hi = lat_c - dlat / 2, lat_c + dlat / 2
    lon_lo, lon_hi = lon_c - dlon / 2, lon_c + dlon / 2
    coords = (
        f"{lon_lo},{lat_lo},0 {lon_hi},{lat_lo},0 {lon_hi},{lat_hi},0 "
        f"{lon_lo},{lat_hi},0 {lon_lo},{lat_lo},0"
    )
    return (
        f"<Placemark><name>{name}</name><styleUrl>#{style_id}</styleUrl>"
        f"<description><![CDATA[{description}]]></description>"
        f"<Polygon><tessellate>1</tessellate><outerBoundaryIs><LinearRing>"
        f"<coordinates>{coords}</coordinates></LinearRing></outerBoundaryIs></Polygon>"
        f"</Placemark>"
    )


def export_state_vector_kmz(
    runs, save_path,
    roi_color="3388CC", roi_alpha=90, buffer_color="888888", buffer_alpha=60,
    site_color="FF0000", site_alpha=200,
):
    """
    Write one .kmz overlaying each run's native-grid-cell state vector pixels
    on Google Earth's own imagery/roads/terrain -- the actual context a static
    lon/lat plot can't give (what's really on the ground under a given ROI or
    buffer pixel, or under the specific cluster of pixels a site's own state
    vector element resolves to).

    runs: list of (label, run_dir, lat, lon) tuples -- one top-level KML
    folder per run, each with ROI / Buffer / Site-pixel(s) sub-folders (ROI
    and Buffer split the same way as is_buffer everywhere else in this module:
    StateVector.nc label vs. that run's own nBufferClusters). "Site-pixel(s)"
    highlights every native pixel belonging to the state vector element
    nearest (lat, lon) -- not just the single nearest pixel -- since at coarser
    resolutions (see this notebook family's resolution-comparison discussion)
    one element can cover several native pixels, and seeing that actual
    cluster shape is the point.

    Native-pixel-level (not per-element-dissolved) polygons: e.g. a 12km run
    with ~1000 state vector elements still has ~5500 valid native pixels
    (StateVector.nc's own resolution, before clustering) -- Google Earth
    renders that many simple rectangles without issue, and it's the only way
    to see clustering (one element, several small pixels) vs. a genuine single
    coarse pixel.

    Folder visibility defaults: ROI and Site-pixel(s) on, Buffer off (fewer
    surprises opening the file, buffer is rarely the point of a comparison
    like this) -- toggle any folder on/off in Google Earth's own sidebar.
    """
    import io
    import zipfile

    import numpy as np
    from src.utilities.config_utils import load_config

    roi_line = _kml_color(roi_color, 200)
    roi_fill = _kml_color(roi_color, roi_alpha)
    buffer_line = _kml_color(buffer_color, 180)
    buffer_fill = _kml_color(buffer_color, buffer_alpha)
    site_line = _kml_color(site_color, 255)
    site_fill = _kml_color(site_color, site_alpha)

    styles = f"""
    <Style id="roi_style"><LineStyle><color>{roi_line}</color><width>1</width></LineStyle>
    <PolyStyle><color>{roi_fill}</color></PolyStyle></Style>
    <Style id="buffer_style"><LineStyle><color>{buffer_line}</color><width>1</width></LineStyle>
    <PolyStyle><color>{buffer_fill}</color></PolyStyle></Style>
    <Style id="site_style"><LineStyle><color>{site_line}</color><width>2.5</width></LineStyle>
    <PolyStyle><color>{site_fill}</color></PolyStyle></Style>
    """

    run_folders = []
    for label, run_dir, lat, lon in runs:
        sv = xr.load_dataset(os.path.join(run_dir, "StateVector.nc")).squeeze()
        labels_da = sv["StateVector"]
        sv_values = labels_da.values
        invalid = np.isnan(sv_values)
        n_sv = int(np.nanmax(sv_values))

        run_name = os.path.basename(os.path.normpath(run_dir))
        config_path = os.path.join(run_dir, f"config_{run_name}.yml")
        n_buffer = int(load_config(config_path, validate_hierarchy=False)["nBufferClusters"])
        last_roi_element = n_sv - n_buffer

        site_elem = int(labels_da.sel(lat=lat, lon=lon, method="nearest").values)

        dlat = float(labels_da.lat[1] - labels_da.lat[0])
        dlon = float(labels_da.lon[1] - labels_da.lon[0])

        roi_pms, buffer_pms, site_pms = [], [], []
        lat_vals, lon_vals = labels_da.lat.values, labels_da.lon.values
        for i, lat_c in enumerate(lat_vals):
            for j, lon_c in enumerate(lon_vals):
                if invalid[i, j]:
                    continue
                elem = int(sv_values[i, j])
                desc = f"Element {elem}<br/>lat={lat_c:.4f}, lon={lon_c:.4f}"
                if elem == site_elem:
                    site_pms.append(_kml_pixel_placemark(
                        f"{label} site element {elem}", "site_style", lat_c, lon_c, dlat, dlon, desc,
                    ))
                elif elem > last_roi_element:
                    buffer_pms.append(_kml_pixel_placemark(
                        f"Buffer {elem}", "buffer_style", lat_c, lon_c, dlat, dlon, desc,
                    ))
                else:
                    roi_pms.append(_kml_pixel_placemark(
                        f"ROI {elem}", "roi_style", lat_c, lon_c, dlat, dlon, desc,
                    ))

        run_folders.append(f"""
        <Folder><name>{label}</name>
          <Folder><name>ROI ({len(roi_pms)} pixels)</name><visibility>1</visibility>
            {"".join(roi_pms)}
          </Folder>
          <Folder><name>Buffer ({len(buffer_pms)} pixels)</name><visibility>0</visibility>
            {"".join(buffer_pms)}
          </Folder>
          <Folder><name>Site element ({len(site_pms)} pixels, id={site_elem})</name><visibility>1</visibility>
            {"".join(site_pms)}
          </Folder>
        </Folder>
        """)

    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
<name>State vector pixels</name>
{styles}
{"".join(run_folders)}
</Document>
</kml>"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.kml", kml)
    with open(save_path, "wb") as f:
        f.write(buf.getvalue())

    print(f"Saved: {save_path}")
