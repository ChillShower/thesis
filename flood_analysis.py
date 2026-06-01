"""
Flood analysis — three methods (1 & 2 implemented here)
--------------------------------------------------------
Method 1 : water_frac direct flood extent (single file)
Method 2 : sig0 local neighbourhood pooling (single file)
            → map of  (sig0 - local_mean)  and  local_std

Add these methods to your Loader class.

Usage
-----
    loader = Loader(...)

    # Method 1
    wf_df = loader.floodExtentWaterFrac(file_index=0)

    # Method 2
    pool_df = loader.sig0LocalPooling(file_index=0, n_pixels=5)
"""

import numpy as np
import pandas as pd
import xarray as xr


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1 — Flood extent from water_frac
# ─────────────────────────────────────────────────────────────────────────────

def floodExtentWaterFrac(self,
                          file_index: int = 0,
                          water_frac_threshold: float = 0.5,
                          quality_filter: bool = True,
                          qual_threshold: int = 1,
                          grid_spacing: float = 1 / 500,
                          save_csv: bool = True) -> pd.DataFrame:
    """
    Compute flood extent for a single SWOT file using water_frac directly.

    Parameters
    ----------
    file_index            : index into self.listFile to select the file
    water_frac_threshold  : cells with water_frac >= this are 'flooded'
    quality_filter        : apply wse_qual / water_area_qual filter
    qual_threshold        : max allowed qual flag (0=good, 1=suspect …)
    grid_spacing          : grid resolution in degrees (default 1/500 ≈ 200m)
    save_csv              : save result to CSV

    Returns
    -------
    pd.DataFrame : lon, lat, water_frac, is_flooded  (one row per grid cell)
    """
    param    = 'water_frac'
    qual_var = 'water_area_qual'

    fname = self.listFile[file_index]
    fpath = self.folder + '/' + fname + '.nc'
    print(f"Method 1 — water_frac flood extent")
    print(f"  File [{file_index}]: {fname}")

    ds = xr.open_dataset(fpath)

    if param not in ds:
        ds.close()
        raise ValueError(f"'{param}' not found in {fname}")

    lon  = np.where(ds.longitude.values.ravel() > 180,
                    ds.longitude.values.ravel() - 360,
                    ds.longitude.values.ravel())
    lat  = ds.latitude.values.ravel()
    wf   = ds[param].values.ravel().astype(np.float32)

    mask = ~np.isnan(wf)
    if 'cross_track' in ds:
        ct    = ds.cross_track.values.ravel()
        mask &= np.abs(ct) > 10000
    if quality_filter and qual_var in ds:
        qual  = ds[qual_var].values.ravel()
        mask &= qual <= qual_threshold
    ds.close()

    # clip water_frac to [0, 1] — occasionally slightly outside due to noise
    wf = np.clip(wf, 0.0, 1.0)

    lon_m = lon[mask]
    lat_m = lat[mask]
    wf_m  = wf[mask]

    # ── grid ─────────────────────────────────────────────────────────────────
    region      = [self.bbox['lon_min'], self.bbox['lon_max'],
                   self.bbox['lat_min'], self.bbox['lat_max']]
    lon_edges   = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
    lat_edges   = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    n_lon, n_lat = len(lon_centers), len(lat_centers)

    wf_sum   = np.zeros((n_lat, n_lon), dtype=np.float32)
    wf_count = np.zeros((n_lat, n_lon), dtype=np.float32)

    lon_idx = np.searchsorted(lon_edges, lon_m, side='right') - 1
    lat_idx = np.searchsorted(lat_edges, lat_m, side='right') - 1
    in_bounds = ((lon_idx >= 0) & (lon_idx < n_lon) &
                 (lat_idx >= 0) & (lat_idx < n_lat))

    np.add.at(wf_sum,   (lat_idx[in_bounds], lon_idx[in_bounds]), wf_m[in_bounds])
    np.add.at(wf_count, (lat_idx[in_bounds], lon_idx[in_bounds]), 1.0)

    with np.errstate(invalid='ignore'):
        wf_grid = np.where(wf_count > 0, wf_sum / wf_count, np.nan)

    lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
    valid = wf_count > 0

    result_df = pd.DataFrame({
        'lon':        lons_grid[valid],
        'lat':        lats_grid[valid],
        'water_frac': wf_grid[valid],
        'is_flooded': (wf_grid[valid] >= water_frac_threshold).astype(int),
    })

    n_flood = result_df['is_flooded'].sum()
    print(f"  Valid grid cells : {len(result_df):,}")
    print(f"  Flooded cells    : {n_flood:,}  "
          f"({100*n_flood/max(len(result_df),1):.1f}%  "
          f"at threshold={water_frac_threshold})")

    if save_csv:
        out = self.folder + f'/_flood_waterfrac_idx{file_index}.csv'
        result_df.to_csv(out, index=False)
        print(f"  Saved → {out}")

    _plot_flood_waterfrac(result_df, water_frac_threshold, fname, file_index,
                          self.folder)
    return result_df


def _plot_flood_waterfrac(df, threshold, fname, file_index, folder):
    import matplotlib.pyplot as plt
    use_cartopy = _try_cartopy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    kw = _scatter_kw(use_cartopy)

    # left — continuous water_frac
    ax = axes[0]
    if use_cartopy:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        fig.delaxes(ax)
        ax = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.LAND, facecolor='#e8e4d8', alpha=0.4)
        ax.add_feature(cfeature.RIVERS, lw=0.4, edgecolor='steelblue', alpha=0.5)

    sc = ax.scatter(df['lon'], df['lat'], c=df['water_frac'],
                    cmap='Blues', s=3, vmin=0, vmax=1,
                    linewidths=0, alpha=0.9, **kw)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
    cb.set_label('water_frac', fontsize=9)
    ax.set_title(f'water_frac (continuous)\n[{fname[:45]}]',
                 fontsize=10, fontweight='bold')

    # right — binary flood mask
    ax2 = axes[1]
    if use_cartopy:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        fig.delaxes(ax2)
        ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        ax2.add_feature(cfeature.COASTLINE, lw=0.5)
        ax2.add_feature(cfeature.LAND, facecolor='#e8e4d8', alpha=0.4)
        ax2.add_feature(cfeature.RIVERS, lw=0.4, edgecolor='steelblue', alpha=0.5)

    colors = df['is_flooded'].map({1: '#1d70bf', 0: '#d4c5a9'})
    ax2.scatter(df['lon'], df['lat'], c=colors, s=3,
                linewidths=0, alpha=0.9, **kw)

    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color='#1d70bf', label=f'Flooded (≥{threshold})'),
                         Patch(color='#d4c5a9', label='Not flooded')],
               loc='lower right', fontsize=8)
    ax2.set_title(f'Flood mask  (threshold={threshold})\n[{fname[:45]}]',
                  fontsize=10, fontweight='bold')

    fig.suptitle(f'Method 1 — water_frac flood extent  [index {file_index}]',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = folder + f'/_flood_waterfrac_idx{file_index}_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved map → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2 — sig0 local neighbourhood pooling
# ─────────────────────────────────────────────────────────────────────────────

def sig0LocalPooling(self,
                      file_index: int = 0,
                      n_pixels: int = 5,
                      quality_filter: bool = True,
                      qual_threshold: int = 1,
                      grid_spacing: float = 1 / 500,
                      save_csv: bool = True) -> pd.DataFrame:
    """
    For each grid cell, compute:
        • local_mean  : mean sig0 in the n_pixels × n_pixels neighbourhood
        • local_std   : std  sig0 in the neighbourhood
        • diff_to_mean: sig0_cell - local_mean  (how anomalous this cell is)

    A cell with very low diff_to_mean (much lower than neighbours) is
    behaving like specular water. A low local_std means the neighbourhood
    is homogeneous (stable signal, likely same land-cover class throughout).

    Parameters
    ----------
    file_index    : index into self.listFile
    n_pixels      : half-size of the neighbourhood square (total: (2n+1)²-1)
                    e.g. n_pixels=2 → 5×5 window minus centre
    quality_filter / qual_threshold : same as other methods
    grid_spacing  : must match computeWaterProbability()
    save_csv      : write result to CSV

    Returns
    -------
    pd.DataFrame: lon, lat, sig0, local_mean, local_std, diff_to_mean
    """
    from scipy.ndimage import generic_filter

    param    = 'sig0'
    qual_var = 'sig0_qual'

    fname = self.listFile[file_index]
    fpath = self.folder + '/' + fname + '.nc'
    print(f"Method 2 — sig0 local pooling  (n_pixels={n_pixels})")
    print(f"  File [{file_index}]: {fname}")

    ds = xr.open_dataset(fpath)
    if param not in ds:
        ds.close()
        raise ValueError(f"'{param}' not found in {fname}")

    lon  = np.where(ds.longitude.values.ravel() > 180,
                    ds.longitude.values.ravel() - 360,
                    ds.longitude.values.ravel())
    lat  = ds.latitude.values.ravel()
    sig0 = ds[param].values.ravel().astype(np.float32)

    mask = ~np.isnan(sig0)
    if 'cross_track' in ds:
        ct    = ds.cross_track.values.ravel()
        mask &= np.abs(ct) > 10000
    if quality_filter and qual_var in ds:
        qual  = ds[qual_var].values.ravel()
        mask &= qual <= qual_threshold
    ds.close()

    # ── grid ─────────────────────────────────────────────────────────────────
    region      = [self.bbox['lon_min'], self.bbox['lon_max'],
                   self.bbox['lat_min'], self.bbox['lat_max']]
    lon_edges   = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
    lat_edges   = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    n_lon, n_lat = len(lon_centers), len(lat_centers)

    sig0_sum   = np.zeros((n_lat, n_lon), dtype=np.float64)
    sig0_count = np.zeros((n_lat, n_lon), dtype=np.float32)

    lon_m   = lon[mask]
    lat_m   = lat[mask]
    sig0_m  = sig0[mask]

    lon_idx = np.searchsorted(lon_edges, lon_m, side='right') - 1
    lat_idx = np.searchsorted(lat_edges, lat_m, side='right') - 1
    in_bounds = ((lon_idx >= 0) & (lon_idx < n_lon) &
                 (lat_idx >= 0) & (lat_idx < n_lat))

    np.add.at(sig0_sum,   (lat_idx[in_bounds], lon_idx[in_bounds]), sig0_m[in_bounds])
    np.add.at(sig0_count, (lat_idx[in_bounds], lon_idx[in_bounds]), 1.0)

    with np.errstate(invalid='ignore'):
        sig0_grid = np.where(sig0_count > 0, sig0_sum / sig0_count, np.nan)

    # ── neighbourhood pooling via scipy generic_filter ────────────────────────
    # window = (2*n_pixels+1) × (2*n_pixels+1)
    win = 2 * n_pixels + 1

    def _nanmean_excl_centre(values):
        """Mean of neighbourhood excluding the centre cell."""
        centre_idx = len(values) // 2
        neighbours = np.concatenate([values[:centre_idx], values[centre_idx+1:]])
        valid = neighbours[~np.isnan(neighbours)]
        return np.mean(valid) if len(valid) > 0 else np.nan

    def _nanstd_excl_centre(values):
        """Std of neighbourhood excluding the centre cell."""
        centre_idx = len(values) // 2
        neighbours = np.concatenate([values[:centre_idx], values[centre_idx+1:]])
        valid = neighbours[~np.isnan(neighbours)]
        return np.std(valid, ddof=1) if len(valid) > 1 else np.nan

    print(f"  Running {win}×{win} neighbourhood filter on "
          f"{n_lat}×{n_lon} grid …")

    local_mean = generic_filter(sig0_grid, _nanmean_excl_centre,
                                size=win, mode='constant', cval=np.nan)
    local_std  = generic_filter(sig0_grid, _nanstd_excl_centre,
                                size=win, mode='constant', cval=np.nan)

    diff_to_mean = sig0_grid - local_mean   # negative = lower than surroundings

    # ── build output DataFrame ────────────────────────────────────────────────
    lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
    valid = sig0_count > 0

    result_df = pd.DataFrame({
        'lon':          lons_grid[valid],
        'lat':          lats_grid[valid],
        'sig0':         sig0_grid[valid].astype(np.float32),
        'local_mean':   local_mean[valid].astype(np.float32),
        'local_std':    local_std[valid].astype(np.float32),
        'diff_to_mean': diff_to_mean[valid].astype(np.float32),
    })

    print(f"  Grid cells with data: {len(result_df):,}")

    if save_csv:
        out = self.folder + f'/_sig0_pooling_idx{file_index}_n{n_pixels}.csv'
        result_df.to_csv(out, index=False)
        print(f"  Saved → {out}")

    _plot_sig0_pooling(result_df, n_pixels, fname, file_index, self.folder)
    return result_df


def _plot_sig0_pooling(df, n_pixels, fname, file_index, folder):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    use_cartopy = _try_cartopy()
    fig, axes   = plt.subplots(1, 2, figsize=(16, 6))
    win = 2 * n_pixels + 1

    def _make_ax(fig, axes, idx, use_cartopy):
        if use_cartopy:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            fig.delaxes(axes[idx])
            ax = fig.add_subplot(1, 2, idx + 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.LAND, facecolor='#e8e4d8', alpha=0.4)
            ax.add_feature(cfeature.RIVERS, lw=0.4, edgecolor='steelblue', alpha=0.5)
            return ax
        return axes[idx]

    kw = _scatter_kw(use_cartopy)

    # — left: diff to local mean ———————————————————————————————————————————————
    ax1 = _make_ax(fig, axes, 0, use_cartopy)
    diff = df['diff_to_mean'].values
    lim  = np.nanpercentile(np.abs(diff), 98)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    sc1 = ax1.scatter(df['lon'], df['lat'], c=diff,
                      cmap='RdBu', norm=norm, s=3, linewidths=0, alpha=0.9, **kw)
    cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.03, pad=0.04)
    cb1.set_label('sig0 − local mean', fontsize=9)
    ax1.set_title(f'Difference to local mean  ({win}×{win} window)\n'
                  f'Blue = lower than surroundings (water candidate)',
                  fontsize=10, fontweight='bold')

    # — right: local std ——————————————————————————————————————————————————————
    ax2 = _make_ax(fig, axes, 1, use_cartopy)
    std_vals = df['local_std'].values
    vmax_std = np.nanpercentile(std_vals, 98)

    sc2 = ax2.scatter(df['lon'], df['lat'], c=std_vals,
                      cmap='YlOrRd', s=3, vmin=0, vmax=vmax_std,
                      linewidths=0, alpha=0.9, **kw)
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.03, pad=0.04)
    cb2.set_label('local std(sig0)', fontsize=9)
    ax2.set_title(f'Local std  ({win}×{win} window)\n'
                  f'Low = homogeneous area,  High = mixed/edge',
                  fontsize=10, fontweight='bold')

    info = (f"file index: {file_index}  |  n_pixels: {n_pixels}  |  "
            f"window: {win}×{win}  |  n cells: {len(df):,}")
    fig.text(0.5, 0.01, info, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    fig.suptitle(f'Method 2 — sig0 local pooling  [{fname[:55]}]',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = folder + f'/_sig0_pooling_idx{file_index}_n{n_pixels}_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved map → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3 — log1p(sig0) thresholding, single file, compare to Sentinel-2
# ─────────────────────────────────────────────────────────────────────────────

def sig0ThresholdWater(self,
                        file_index: int = 0,
                        threshold: float = 5.0,
                        quality_filter: bool = True,
                        qual_threshold: int = 1,
                        grid_spacing: float = 1 / 500,
                        save_csv: bool = True) -> pd.DataFrame:
    """
    Classify water using log1p(sig0) < threshold for a single file.
    Grids the result and outputs a binary is_water map.

    Parameters
    ----------
    file_index     : index into self.listFile
    threshold      : log1p(sig0) below this = water
    quality_filter : apply sig0_qual filter
    qual_threshold : max allowed qual flag
    grid_spacing   : grid resolution in degrees (default 1/500)
    save_csv       : save result to CSV

    Returns
    -------
    pd.DataFrame : lon, lat, log1p_sig0, is_water
    """
    param    = 'sig0'
    qual_var = 'sig0_qual'

    fname = self.listFile[file_index]
    fpath = self.folder + '/' + fname + '.nc'
    print(f"Method 3 — log1p(sig0) threshold={threshold}")
    print(f"  File [{file_index}]: {fname}")

    ds = xr.open_dataset(fpath)
    if param not in ds:
        ds.close()
        raise ValueError(f"'{param}' not found in {fname}")

    lon  = np.where(ds.longitude.values.ravel() > 180,
                    ds.longitude.values.ravel() - 360,
                    ds.longitude.values.ravel())
    lat  = ds.latitude.values.ravel()
    sig0 = ds[param].values.ravel().astype(np.float32)

    mask = ~np.isnan(sig0)
    mask &= (lon >= self.bbox['lon_min']) & (lon <= self.bbox['lon_max'])
    mask &= (lat >= self.bbox['lat_min']) & (lat <= self.bbox['lat_max'])
    if 'cross_track' in ds:
        mask &= np.abs(ds.cross_track.values.ravel()) > 10000
    if quality_filter and qual_var in ds:
        mask &= ds[qual_var].values.ravel() <= qual_threshold
    ds.close()

    log_sig0 = np.log1p(np.clip(sig0[mask], 0, None))
    is_water = (log_sig0 > threshold).astype(np.int8)
    lon_m, lat_m = lon[mask], lat[mask]

    print(f"  Valid pts : {mask.sum():,}")
    print(f"  Water pts : {is_water.sum():,}  "
          f"({100*is_water.sum()/max(mask.sum(),1):.1f}%)")

    # ── grid ─────────────────────────────────────────────────────────────────
    region      = [self.bbox['lon_min'], self.bbox['lon_max'],
                   self.bbox['lat_min'], self.bbox['lat_max']]
    lon_edges   = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
    lat_edges   = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    n_lon, n_lat = len(lon_centers), len(lat_centers)

    sig0_sum    = np.zeros((n_lat, n_lon), dtype=np.float32)
    water_sum   = np.zeros((n_lat, n_lon), dtype=np.float32)
    cell_count  = np.zeros((n_lat, n_lon), dtype=np.float32)

    lon_idx = np.searchsorted(lon_edges, lon_m, side='right') - 1
    lat_idx = np.searchsorted(lat_edges, lat_m, side='right') - 1
    in_bounds = ((lon_idx >= 0) & (lon_idx < n_lon) &
                 (lat_idx >= 0) & (lat_idx < n_lat))

    np.add.at(sig0_sum,   (lat_idx[in_bounds], lon_idx[in_bounds]), log_sig0[in_bounds])
    np.add.at(water_sum,  (lat_idx[in_bounds], lon_idx[in_bounds]), is_water[in_bounds])
    np.add.at(cell_count, (lat_idx[in_bounds], lon_idx[in_bounds]), 1.0)

    with np.errstate(invalid='ignore'):
        sig0_grid  = np.where(cell_count > 0, sig0_sum  / cell_count, np.nan)
        # majority vote per cell: >50% of raw pts classified water → cell is water
        water_grid = np.where(cell_count > 0,
                               (water_sum / cell_count) >= 0.5, np.nan)

    lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
    valid = cell_count > 0

    result_df = pd.DataFrame({
        'lon':         lons_grid[valid],
        'lat':         lats_grid[valid],
        'log1p_sig0':  sig0_grid[valid],
        'is_water':    water_grid[valid].astype(np.int8),
    })

    n_water = result_df['is_water'].sum()
    print(f"  Grid cells : {len(result_df):,}")
    print(f"  Water cells: {n_water:,}  ({100*n_water/max(len(result_df),1):.1f}%)")

    if save_csv:
        out = self.folder + f'/_sig0_threshold_idx{file_index}_thr{threshold}.csv'
        result_df.to_csv(out, index=False)
        print(f"  Saved → {out}")

    _plot_sig0_threshold(result_df, threshold, fname, file_index, self.folder)
    return result_df


def compareSig0ThresholdVsSentinel2(self,
                                     sig0_df: pd.DataFrame,
                                     s2_df: pd.DataFrame,
                                     swot_thresholds: list = None,
                                     s2_threshold: float = 0.5,
                                     save_prefix: str = None):
    """
    Compare sig0 threshold water map (Method 3) against Sentinel-2.
    Wraps compareSWOTvsSentinel2 — is_water is cast to water_prob (0/1).

    Parameters
    ----------
    sig0_df          : output of sig0ThresholdWater()
    s2_df            : output of loadSentinel2Water()
    swot_thresholds  : thresholds to test on water_prob — use [0.5] since
                       is_water is already binary, but you can pass others
    s2_threshold     : S2 water fraction ground-truth threshold
    save_prefix      : output folder (default <folder>/_sig0thr_vs_s2)
    """
    from sentinel2_swot_comparison import compareSWOTvsSentinel2
    import os

    swot_thresholds = swot_thresholds or [0.5]
    save_prefix     = save_prefix or (self.folder + '/_sig0thr_vs_s2')
    os.makedirs(save_prefix, exist_ok=True)

    # cast binary is_water → water_prob so compareSWOTvsSentinel2 is happy
    swot_fmt = sig0_df.copy()
    swot_fmt['water_prob'] = swot_fmt['is_water'].astype(np.float32)

    print("Comparing sig0 threshold (Method 3) vs Sentinel-2 …")
    return compareSWOTvsSentinel2(
        self,
        swot_df         = swot_fmt,
        s2_df           = s2_df,
        swot_thresholds = swot_thresholds,
        s2_threshold    = s2_threshold,
        save_prefix     = save_prefix,
    )


def _plot_sig0_threshold(df, threshold, fname, file_index, folder):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # left — log1p(sig0) continuous
    ax = axes[0]
    sc = ax.scatter(df['lon'], df['lat'], c=df['log1p_sig0'],
                    cmap='RdYlBu', s=3, linewidths=0, alpha=0.9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
    cb.set_label('log1p(sig0)', fontsize=9)
    ax.set_title(f'log1p(sig0) continuous\nthreshold = {threshold}',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')

    # right — binary water mask
    ax2 = axes[1]
    from matplotlib.patches import Patch
    colors = df['is_water'].map({1: '#1d70bf', 0: '#c9a96e'})
    ax2.scatter(df['lon'], df['lat'], c=colors, s=3, linewidths=0, alpha=0.9)
    ax2.legend(handles=[Patch(color='#1d70bf', label=f'Water  (log1p < {threshold})'),
                         Patch(color='#c9a96e', label='Land')],
               loc='lower right', fontsize=8)
    ax2.set_title(f'Binary water mask\nlog1p(sig0) < {threshold}',
                  fontsize=10, fontweight='bold')
    ax2.set_xlabel('Longitude'); ax2.set_ylabel('Latitude')

    n_water = int(df['is_water'].sum())
    info = (f"file index: {file_index}  |  threshold: {threshold}  |  "
            f"water cells: {n_water:,} / {len(df):,}  "
            f"({100*n_water/max(len(df),1):.1f}%)")
    fig.text(0.5, 0.01, info, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    fig.suptitle(f'Method 3 — log1p(sig0) thresholding  [{fname[:55]}]',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = folder + f'/_sig0_threshold_idx{file_index}_thr{threshold}_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved map → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# BRIDGE — make water_frac comparable to Sentinel-2 via compareSWOTvsSentinel2
# ─────────────────────────────────────────────────────────────────────────────

def waterFracToSWOTFormat(wf_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the output of floodExtentWaterFrac() into the format expected
    by compareSWOTvsSentinel2() (which expects a 'water_prob' column).

    water_frac is already a [0,1] fraction so it maps 1-to-1 onto water_prob.

    Parameters
    ----------
    wf_df : output of floodExtentWaterFrac()

    Returns
    -------
    pd.DataFrame with columns: lon, lat, water_prob  (plus original columns)
    """
    out = wf_df.copy()
    out['water_prob'] = out['water_frac']
    return out


def compareWaterFracVsSentinel2(self,
                                 wf_df: pd.DataFrame,
                                 s2_df: pd.DataFrame,
                                 swot_thresholds: list = None,
                                 s2_threshold: float = 0.5,
                                 save_prefix: str = None):
    """
    Convenience wrapper: run the full Sentinel-2 comparison using water_frac
    (Method 1) instead of the sig0-based water_prob.

    Parameters
    ----------
    wf_df            : output of floodExtentWaterFrac()
    s2_df            : output of loadSentinel2Water()
    swot_thresholds  : water_frac thresholds to test (default [0.3, 0.5, 0.7])
    s2_threshold     : S2 water fraction threshold for ground truth
    save_prefix      : output folder prefix (defaults to self.folder)

    Returns
    -------
    merged pd.DataFrame (same as compareSWOTvsSentinel2)
    """
    from sentinel2_swot_comparison import compareSWOTvsSentinel2

    swot_thresholds = swot_thresholds or [0.3, 0.5, 0.7]
    save_prefix     = save_prefix or (self.folder + '/_waterfrac_vs_s2')
    import os; os.makedirs(save_prefix, exist_ok=True)

    swot_fmt = waterFracToSWOTFormat(wf_df)

    print("Comparing water_frac (Method 1) vs Sentinel-2 …")
    return compareSWOTvsSentinel2(
        self,
        swot_df          = swot_fmt,
        s2_df            = s2_df,
        swot_thresholds  = swot_thresholds,
        s2_threshold     = s2_threshold,
        save_prefix      = save_prefix,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers (copy from sentinel2_swot_comparison.py if already imported)
# ─────────────────────────────────────────────────────────────────────────────

def _try_cartopy():
    try:
        import cartopy.crs  # noqa
        return True
    except ImportError:
        return False

def _scatter_kw(use_cartopy):
    if use_cartopy:
        import cartopy.crs as ccrs
        return dict(transform=ccrs.PlateCarree())
    return {}
