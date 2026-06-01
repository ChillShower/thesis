"""
Sentinel-1 SAR water detection — parallel to loadSentinel2Water / compareSWOTvsSentinel2
------------------------------------------------------------------------------------------
Add these methods to your existing Loader class.

Sentinel-1 GRD backscatter (VV or VH polarisation) stored as a GeoTIFF.
Water pixels have characteristically LOW backscatter (smooth surface = specular
reflection away from sensor).  Typical thresholds in dB:
    VV: < −15 dB   (open water over land)
    VH: < −20 dB

Usage example:
    loader = Loader(...)
    swot_df = loader.computeWaterProbability(...)

    s1_frac = loader.loadSentinel1Water(
        tiff_path      = "path/to/S1_VV.tif",
        db_threshold   = -15.0,        # pixels BELOW this → water
        input_is_db    = True,         # set False if stored as linear power
    )

    loader.compareSWOTvsSentinel1(
        swot_df         = swot_df,
        s1_df           = s1_frac,
        swot_thresholds = [0.3, 0.5, 0.7],
    )
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import rasterio



# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load Sentinel-1 → backscatter threshold → reproject onto SWOT grid
# ─────────────────────────────────────────────────────────────────────────────
def loadSentinel1Water(self,
                       tiff_path: str,
                       db_threshold: float = -15.0,
                       input_is_db: bool = True,
                       grid_spacing: float = 1 / 500,
                       save_csv: bool = True) -> pd.DataFrame:
    try:
        import rasterio
        from osgeo import gdal
    except ImportError:
        raise ImportError("rasterio and gdal are required")

    import tempfile, os

    # ── 1. Build SWOT target grid ─────────────────────────────────────────────
    region = [self.bbox['lon_min'], self.bbox['lon_max'],
              self.bbox['lat_min'], self.bbox['lat_max']]

    lon_edges   = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
    lat_edges   = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    n_lon = len(lon_centers)
    n_lat = len(lat_centers)

    water_count = np.zeros((n_lat, n_lon), dtype=np.float32)
    total_count = np.zeros((n_lat, n_lon), dtype=np.float32)
    db_sum      = np.zeros((n_lat, n_lon), dtype=np.float64)

    # ── 2. Warp using embedded GCPs → temp WGS84 GeoTIFF clipped to bbox ────
    print("  Warping Sentinel-1 using GCPs...")
    tmp = tempfile.NamedTemporaryFile(suffix='.tif', delete=False)
    tmp.close()

    warp_opts = gdal.WarpOptions(
        dstSRS       = 'EPSG:4326',
        format       = 'GTiff',
        resampleAlg  = 'bilinear',
        outputBounds = (region[0], region[2], region[1], region[3]),
    )
    gdal.Warp(tmp.name, tiff_path, options=warp_opts)

    # ── 3. Read warped result in chunks, classify, bin onto SWOT grid ────────
    with rasterio.open(tmp.name) as src:
        nodata          = src.nodata
        warped_transform = src.transform
        win_h           = src.height
        win_w           = src.width

        print(f"  Warped size  : {win_w} × {win_h} px")
        print(f"  Warped bounds: {src.bounds}")
        print(f"  Input units  : {'dB' if input_is_db else 'linear power'}")
        print(f"  Water threshold: < {db_threshold} dB")

        CHUNK_ROWS = 512
        total_water_px = 0
        total_valid_px = 0

        for row_start in range(0, win_h, CHUNK_ROWS):
            row_end   = min(row_start + CHUNK_ROWS, win_h)
            chunk_win = rasterio.windows.Window(
                col_off = 0,
                row_off = row_start,
                width   = win_w,
                height  = row_end - row_start,
            )

            band = src.read(1, window=chunk_win).astype(np.float32)

            # nodata / invalid mask
            bad = np.zeros(band.shape, dtype=bool)
            if nodata is not None:
                bad |= (band == nodata)
            bad |= (band == 0) | ~np.isfinite(band)
            if not input_is_db:
                bad |= (band <= 0)

            # convert to dB if needed
            with np.errstate(divide='ignore', invalid='ignore'):
                if input_is_db:
                    db_band = np.where(bad, np.nan, band)
                else:
                    db_band = np.where(bad, np.nan,
                                       10.0 * np.log10(band.astype(np.float64)))

            is_water = db_band < db_threshold
            is_valid  = ~bad

            total_water_px += int(is_water.sum())
            total_valid_px += int(is_valid.sum())

            # pixel coordinates → WGS-84 (already warped, transform is direct)
            rows_c, cols_c = np.where(is_valid)
            abs_rows = rows_c + row_start

            xs_n, ys_n = rasterio.transform.xy(
                warped_transform, abs_rows, cols_c, offset='center'
            )
            lons_px = np.array(xs_n, dtype=np.float64)
            lats_px = np.array(ys_n, dtype=np.float64)

            water_vals = is_water[rows_c, cols_c].astype(np.float32)
            db_vals    = db_band [rows_c, cols_c].astype(np.float64)
            db_vals    = np.where(np.isnan(db_vals), 0.0, db_vals)

            # bin onto SWOT grid
            lon_idx = np.searchsorted(lon_edges, lons_px, side='right') - 1
            lat_idx = np.searchsorted(lat_edges, lats_px, side='right') - 1
            in_bounds = (
                (lon_idx >= 0) & (lon_idx < n_lon) &
                (lat_idx >= 0) & (lat_idx < n_lat)
            )
            np.add.at(water_count, (lat_idx[in_bounds], lon_idx[in_bounds]),
                      water_vals[in_bounds])
            np.add.at(total_count, (lat_idx[in_bounds], lon_idx[in_bounds]), 1.0)
            np.add.at(db_sum,      (lat_idx[in_bounds], lon_idx[in_bounds]),
                      db_vals[in_bounds])

            del band, bad, db_band, is_water, is_valid
            del rows_c, cols_c, abs_rows, xs_n, ys_n
            del lons_px, lats_px, water_vals, db_vals, lon_idx, lat_idx, in_bounds

            print(f"    chunk rows {row_start:5d}–{row_end:5d} done", end='\r')

    os.unlink(tmp.name)

    print(f"\n  Sentinel-1 water pixels : {total_water_px:,} / {total_valid_px:,} "
          f"({100*total_water_px/max(total_valid_px,1):.1f}%)")

    with np.errstate(invalid='ignore'):
        s1_frac    = np.where(total_count > 0, water_count / total_count, np.nan)
        s1_mean_db = np.where(total_count > 0, db_sum / total_count,      np.nan)

    lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
    valid = total_count > 0

    result_df = pd.DataFrame({
        'lon':           lons_grid[valid],
        'lat':           lats_grid[valid],
        's1_water_frac': s1_frac[valid],
        's1_water_px':   water_count[valid].astype(int),
        's1_total_px':   total_count[valid].astype(int),
        's1_mean_db':    s1_mean_db[valid],
    })

    print(f"  SWOT grid cells covered by Sentinel-1: {len(result_df):,}")
    print(f"  Cells with >50% water (S1):             "
          f"{(result_df['s1_water_frac'] >= 0.5).sum():,}")

    if save_csv:
        out_path = self.folder + '/_sentinel1_water_frac.csv'
        result_df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}")

    return result_df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Compare SWOT vs Sentinel-1
# ─────────────────────────────────────────────────────────────────────────────

def compareSWOTvsSentinel1(self,
                            swot_df: pd.DataFrame,
                            s1_df:   pd.DataFrame,
                            swot_thresholds: list = None,
                            s1_threshold:    float = 0.5,
                            save_prefix:     str   = None) -> pd.DataFrame:
    """
    Merge SWOT water probability with Sentinel-1 water fraction on the shared
    grid, then produce:
        • Panel map  : 3 maps (SWOT prob | S1 water frac | S1 mean dB | difference)
        • Confusion map + stats for each SWOT threshold

    Parameters
    ----------
    swot_df          : output of computeWaterProbability()
    s1_df            : output of loadSentinel1Water()
    swot_thresholds  : SWOT probability thresholds to test; default [0.3, 0.5, 0.7]
    s1_threshold     : S1 water fraction threshold for ground-truth binary mask
                       (default 0.5)
    save_prefix      : prefix for output files; defaults to self.folder

    Returns
    -------
    merged_df : pd.DataFrame with both sources aligned + binary columns
    """
    if swot_thresholds is None:
        swot_thresholds = [0.3, 0.5, 0.7]

    save_prefix = save_prefix or self.folder

    # ── 1. Merge on grid cell ─────────────────────────────────────────────────
    swot_df = swot_df.copy()
    s1_df   = s1_df.copy()
    for df in (swot_df, s1_df):
        df['lon_r'] = df['lon'].round(8)
        df['lat_r'] = df['lat'].round(8)

    merged = pd.merge(
        swot_df[['lon_r', 'lat_r', 'lon', 'lat', 'water_prob']],
        s1_df  [['lon_r', 'lat_r', 's1_water_frac', 's1_mean_db']],
        on=['lon_r', 'lat_r'],
        how='inner'
    ).drop(columns=['lon_r', 'lat_r'])

    n_shared = len(merged)
    print(f"\nShared grid cells (SWOT ∩ Sentinel-1): {n_shared:,}")
    if n_shared == 0:
        raise ValueError("No overlapping grid cells — check bbox / grid_spacing alignment.")

    # ── 2. Panel map (4 panels to include mean dB) ───────────────────────────
    _s1_plot_comparison_panels(merged, swot_thresholds[0], s1_threshold,
                                save_prefix)

    # ── 3. Difference maps + confusion matrices ───────────────────────────────
    stats_rows = []
    for thr in swot_thresholds:
        stats = _s1_plot_diff_and_confusion(merged, thr, s1_threshold,
                                             save_prefix)
        stats_rows.append(stats)

    # ── 4. Summary table ──────────────────────────────────────────────────────
    stats_df = pd.DataFrame(stats_rows)
    print("\n" + "═" * 62)
    print(f"  Confusion-matrix summary  (S1 threshold = {s1_threshold:.0%})")
    print("═" * 62)
    print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("═" * 62)

    out_stats = save_prefix + '/_swot_s1_stats.csv'
    stats_df.to_csv(out_stats, index=False)
    print(f"\nSaved stats → {out_stats}")

    return merged


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Internal plotting helpers  (S1 versions)
# ─────────────────────────────────────────────────────────────────────────────

def _try_cartopy():
    return False  # force plain matplotlib — avoids axes projection mismatch


def _s1_get_ax(fig, pos, use_cartopy):
    if use_cartopy:
        import cartopy.crs as ccrs
        return fig.add_subplot(*pos, projection=ccrs.PlateCarree())
    return fig.add_subplot(*pos)


def _s1_add_geo_features(ax, use_cartopy):
    if use_cartopy:
        import cartopy.feature as cfeature
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.BORDERS,   lw=0.3, linestyle=':')
        ax.add_feature(cfeature.LAND,      facecolor='#e8e4d8', alpha=0.5)
        ax.add_feature(cfeature.RIVERS,    lw=0.4, edgecolor='steelblue', alpha=0.6)


def _s1_scatter_kw(use_cartopy):
    if use_cartopy:
        import cartopy.crs as ccrs
        return dict(transform=ccrs.PlateCarree())
    return {}


def _s1_plot_comparison_panels(merged, swot_thr, s1_thr, save_prefix):
    """4-panel map: SWOT prob | S1 water frac | S1 mean dB | difference."""
    use_cartopy = _try_cartopy()

    fig = plt.figure(figsize=(22, 6))
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.07)
    kw  = _s1_scatter_kw(use_cartopy)
    s   = 3

    # Panel 1 — SWOT water probability
    ax1 = fig.add_subplot(gs[0])
    _s1_add_geo_features(ax1, use_cartopy)
    sc1 = ax1.scatter(merged['lon'], merged['lat'],
                      c=merged['water_prob'], cmap='Blues',
                      s=s, vmin=0, vmax=1, linewidths=0, alpha=0.9, **kw)
    fig.colorbar(sc1, ax=ax1, fraction=0.03, pad=0.04).set_label(
        'Water probability', fontsize=8)
    ax1.set_title('SWOT water probability', fontsize=10, fontweight='bold')

    # Panel 2 — S1 water fraction
    ax2 = fig.add_subplot(gs[1])
    _s1_add_geo_features(ax2, use_cartopy)
    sc2 = ax2.scatter(merged['lon'], merged['lat'],
                      c=merged['s1_water_frac'], cmap='Blues',
                      s=s, vmin=0, vmax=1, linewidths=0, alpha=0.9, **kw)
    fig.colorbar(sc2, ax=ax2, fraction=0.03, pad=0.04).set_label(
        'S1 water fraction', fontsize=8)
    ax2.set_title('Sentinel-1 water fraction', fontsize=10, fontweight='bold')

    # Panel 3 — S1 mean backscatter (dB)
    ax3 = fig.add_subplot(gs[2])
    _s1_add_geo_features(ax3, use_cartopy)
    db_vals = merged['s1_mean_db']
    vmin_db = np.nanpercentile(db_vals, 2)
    vmax_db = np.nanpercentile(db_vals, 98)
    sc3 = ax3.scatter(merged['lon'], merged['lat'],
                      c=db_vals, cmap='RdYlBu',
                      s=s, vmin=vmin_db, vmax=vmax_db,
                      linewidths=0, alpha=0.9, **kw)
    fig.colorbar(sc3, ax=ax3, fraction=0.03, pad=0.04).set_label(
        'Mean backscatter (dB)', fontsize=8)
    ax3.set_title('Sentinel-1 mean backscatter', fontsize=10, fontweight='bold')

    # Panel 4 — Raw difference SWOT − S1 frac
    diff = merged['water_prob'] - merged['s1_water_frac']
    lim  = max(abs(diff).max(), 0.01)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    ax4 = fig.add_subplot(gs[3])
    _s1_add_geo_features(ax4, use_cartopy)
    sc4 = ax4.scatter(merged['lon'], merged['lat'],
                      c=diff, cmap='RdBu', norm=norm,
                      s=s, linewidths=0, alpha=0.9, **kw)
    fig.colorbar(sc4, ax=ax4, fraction=0.03, pad=0.04).set_label(
        'SWOT − S1', fontsize=8)
    ax4.set_title('Difference  (SWOT − S1)', fontsize=10, fontweight='bold')

    info = (f"n cells: {len(merged):,}  |  "
            f"mean diff: {diff.mean():.3f}  |  RMSE: {np.sqrt((diff**2).mean()):.3f}")
    fig.text(0.5, 0.01, info, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    fig.suptitle('SWOT vs Sentinel-1 — Water detection comparison',
                 fontsize=13, fontweight='bold', y=1.01)

    out = save_prefix + '/_swot_s1_panel_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved panel map → {out}")


def _s1_plot_diff_and_confusion(merged, swot_thr, s1_thr, save_prefix):
    """Confusion map + stats for a given SWOT threshold against S1 ground truth."""
    swot_water = merged['water_prob']    >= swot_thr
    s1_water   = merged['s1_water_frac'] >= s1_thr

    TP = ( swot_water &  s1_water).sum()
    TN = (~swot_water & ~s1_water).sum()
    FP = ( swot_water & ~s1_water).sum()
    FN = (~swot_water &  s1_water).sum()
    n  = len(merged)

    precision = TP / max(TP + FP, 1)
    recall    = TP / max(TP + FN, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy  = (TP + TN) / n
    iou       = TP / max(TP + FP + FN, 1)

    code = np.where(
         swot_water &  s1_water,  3,
        np.where(~swot_water & ~s1_water, 0,
        np.where( swot_water & ~s1_water, 2, 1))
    )
    colour_map = {0: '#d4e6b5', 1: '#f4a261', 2: '#e63946', 3: '#1d70bf'}

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    for label, col, code_val in [
        ('TN (correct land)', '#d4e6b5', 0),
        ('FN (missed water)', '#f4a261', 1),
        ('FP (false water)',  '#e63946', 2),
        ('TP (correct water)','#1d70bf', 3),
    ]:
        mask = code == code_val
        if mask.any():
            ax.scatter(merged.loc[mask, 'lon'], merged.loc[mask, 'lat'],
                       c=col, s=3, linewidths=0, alpha=0.9,
                       label=f'{label} ({mask.sum():,})')

    ax.legend(loc='lower right', fontsize=8, markerscale=3,
              framealpha=0.85, edgecolor='gray')
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude',  fontsize=9)
    ax.set_title(
        f'Confusion map  (SWOT thr={swot_thr:.0%} | S1 thr={s1_thr:.0%})',
        fontsize=11, fontweight='bold')

    ax2 = axes[1]
    ax2.axis('off')
    table = ax2.table(
        cellText  = [[f'TP\n{TP:,}', f'FN\n{FN:,}'],
                     [f'FP\n{FP:,}', f'TN\n{TN:,}']],
        rowLabels = ['SWOT = Water', 'SWOT = Land'],
        colLabels = ['S1 = Water',   'S1 = Land'],
        cellColours = [['#1d70bf', '#f4a261'], ['#e63946', '#d4e6b5']],
        loc='center', cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.6, 2.8)

    stats_text = (
        f"Accuracy  : {accuracy:.3f}\n"
        f"Precision : {precision:.3f}\n"
        f"Recall    : {recall:.3f}\n"
        f"F1 score  : {f1:.3f}\n"
        f"IoU       : {iou:.3f}\n"
        f"n cells   : {n:,}"
    )
    ax2.text(0.72, 0.18, stats_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment='bottom', family='monospace',
             bbox=dict(boxstyle='round', facecolor='#f8f9fa', alpha=0.9))

    plt.tight_layout()
    out = save_prefix + f'/_swot_s1_confusion_{int(swot_thr*100)}pct.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  thr={swot_thr:.0%} → "
          f"Acc={accuracy:.3f}  Prec={precision:.3f}  "
          f"Rec={recall:.3f}  F1={f1:.3f}  IoU={iou:.3f}  "
          f"(TP={TP} TN={TN} FP={FP} FN={FN})")
    print(f"  Saved → {out}")

    return dict(swot_threshold=swot_thr, s1_threshold=s1_thr,
                TP=TP, TN=TN, FP=FP, FN=FN,
                accuracy=accuracy, precision=precision,
                recall=recall, f1=f1, iou=iou, n_cells=n)

def compareSig0VsSentinel1(self,
                            sig0_df: pd.DataFrame,
                            s1_df:   pd.DataFrame,
                            sig0_thresholds: list = None,
                            s1_threshold:    float = 0.5,
                            save_prefix:     str   = None) -> pd.DataFrame:
    """
    Compare sig0ThresholdWater output against Sentinel-1 water fraction.
    sig0_df must have columns: lon, lat, water (bool or 0/1)
    """
    if sig0_thresholds is None:
        sig0_thresholds = [0.3, 0.5, 0.7]

    save_prefix = save_prefix or self.folder

    # sig0ThresholdWater returns binary water column — convert to float prob
    sig0_df = sig0_df.copy()
    s1_df   = s1_df.copy()

    # normalize to water_prob float if needed
    if 'water_prob' not in sig0_df.columns:
        if 'is_water' in sig0_df.columns:
            sig0_df['water_prob'] = sig0_df['is_water'].astype(float)
        else:
            raise ValueError("sig0_df must have a 'water' or 'water_prob' column")

    for df in (sig0_df, s1_df):
        df['lon_r'] = df['lon'].round(8)
        df['lat_r'] = df['lat'].round(8)

    merged = pd.merge(
        sig0_df[['lon_r', 'lat_r', 'lon', 'lat', 'water_prob']],
        s1_df  [['lon_r', 'lat_r', 's1_water_frac', 's1_mean_db']],
        on=['lon_r', 'lat_r'],
        how='inner'
    ).drop(columns=['lon_r', 'lat_r'])

    n_shared = len(merged)
    print(f"\nShared grid cells (sig0 ∩ Sentinel-1): {n_shared:,}")
    if n_shared == 0:
        raise ValueError("No overlapping grid cells — check bbox / grid_spacing alignment.")

    _s1_plot_comparison_panels(merged, sig0_thresholds[0], s1_threshold, save_prefix)

    stats_rows = []
    for thr in sig0_thresholds:
        stats = _s1_plot_diff_and_confusion(merged, thr, s1_threshold, save_prefix)
        stats_rows.append(stats)

    stats_df = pd.DataFrame(stats_rows)
    print("\n" + "═" * 62)
    print(f"  Confusion-matrix summary  (S1 threshold = {s1_threshold:.0%})")
    print("═" * 62)
    print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("═" * 62)

    out_stats = save_prefix + '/_sig0_s1_stats.csv'
    stats_df.to_csv(out_stats, index=False)
    print(f"\nSaved stats → {out_stats}")

    return merged

def inspectSentinel1(self,
                     tiff_path: str,
                     input_is_db: bool = False):
    """
    Print backscatter statistics and distribution for a Sentinel-1 GeoTIFF.
    Use this to choose the right db_threshold before running loadSentinel1Water.
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio is required:  pip install rasterio")

    from pyproj import CRS as pCRS, Transformer
    from rasterio.transform import from_bounds as transform_from_bounds

    # KML-derived bounds
    kml_left, kml_right  = -2.382160, 1.238110
    kml_bottom, kml_top  = 43.701740, 45.603474
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:32631", always_xy=True)
    utm_left,  utm_bottom = fwd.transform(kml_left,  kml_bottom)
    utm_right, utm_top    = fwd.transform(kml_right, kml_top)

    with rasterio.open(tiff_path) as src:
        src_transform_override = transform_from_bounds(
            utm_left, utm_bottom, utm_right, utm_top,
            src.width, src.height
        )
        print(f"\n{'═'*55}")
        print(f"  Sentinel-1 file inspection")
        print(f"{'═'*55}")
        print(f"  File       : {tiff_path.split('/')[-1]}")
        print(f"  Size       : {src.width} × {src.height} px")
        print(f"  Bands      : {src.count}")
        print(f"  Dtype      : {src.dtypes[0]}")
        print(f"  Nodata     : {src.nodata}")
        print(f"  Native CRS : {src.crs}")
        print(f"  Override CRS: EPSG:32631 (UTM31N, from KML)")

        # sample center crop to keep it fast (max 2000×2000)
        cx = src.width  // 2
        cy = src.height // 2
        hw = min(1000, src.width  // 2)
        hh = min(1000, src.height // 2)
        sample_win = rasterio.windows.Window(cx - hw, cy - hh, hw * 2, hh * 2)
        band = src.read(1, window=sample_win).astype(np.float32)

    # mask nodata / invalid
    valid = (band > 0) & np.isfinite(band)
    band  = band[valid]

    if len(band) == 0:
        print("  ERROR: no valid pixels found in sample window")
        return

    if input_is_db:
        db = band
    else:
        db = 10.0 * np.log10(band)

    print(f"\n  Backscatter statistics (dB)  — center crop {hw*2}×{hh*2} px")
    print(f"  {'min':<8}: {db.min():.3f}")
    print(f"  {'max':<8}: {db.max():.3f}")
    print(f"  {'mean':<8}: {db.mean():.3f}")
    print(f"  {'std':<8}: {db.std():.3f}")
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  p{p:<7}: {np.percentile(db, p):.3f}")

    print(f"\n  Suggested threshold search range:")
    print(f"    water likely below p10 = {np.percentile(db, 10):.2f} dB")
    print(f"    try: -20, -18, -16, -15, -13, -10")
    print(f"{'═'*55}\n")

    # histogram
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(db, bins=120, color='steelblue', edgecolor='none', alpha=0.85)
    for thr, col in [(-20,'red'), (-15,'orange'), (-10,'green')]:
        ax.axvline(thr, color=col, lw=1.5, linestyle='--',
                   label=f'{thr} dB ({(db < thr).mean()*100:.1f}% water)')
    ax.set_xlabel('Backscatter (dB)', fontsize=10)
    ax.set_ylabel('Pixel count',      fontsize=10)
    ax.set_title('Backscatter distribution — center crop', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)

    ax2 = axes[1]
    ax2.hist(db, bins=120, color='steelblue', edgecolor='none', alpha=0.85,
             cumulative=True, density=True)
    for thr, col in [(-20,'red'), (-15,'orange'), (-10,'green')]:
        frac = (db < thr).mean()
        ax2.axvline(thr, color=col, lw=1.5, linestyle='--',
                    label=f'{thr} dB → {frac*100:.1f}% classified water')
    ax2.set_xlabel('Backscatter (dB)', fontsize=10)
    ax2.set_ylabel('Cumulative fraction', fontsize=10)
    ax2.set_title('Cumulative distribution', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)

    plt.tight_layout()
    out = self.folder + '/_s1_inspect_histogram.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved histogram → {out}")


def plotSentinel1Map(self,
                     tiff_path: str,
                     input_is_db: bool = True,
                     vmin_pct: float = 2.0,
                     vmax_pct: float = 98.0,
                     db_threshold: float = -15.0):
    try:
        import rasterio
        from osgeo import gdal
    except ImportError:
        raise ImportError("rasterio and gdal are required")

    import tempfile, os

    # ── 1. Warp using embedded GCPs → temp WGS84 GeoTIFF ────────────────────
    print("  Warping using GCPs...")
    tmp = tempfile.NamedTemporaryFile(suffix='.tif', delete=False)
    tmp.close()

    warp_opts = gdal.WarpOptions(
        dstSRS      = 'EPSG:4326',
        format      = 'GTiff',
        resampleAlg = 'bilinear',
        width       = 2000,    # downsample for speed
        height      = 0,       # 0 = keep aspect ratio
    )
    result = gdal.Warp(tmp.name, tiff_path, options=warp_opts)
    result = None  # flush

    # ── 2. Read warped result ────────────────────────────────────────────────
    with rasterio.open(tmp.name) as src:
        band      = src.read(1).astype(np.float32)
        bounds    = src.bounds
        print(f"  Warped bounds: {bounds}")

    os.unlink(tmp.name)

    # ── 3. Mask nodata / invalid ─────────────────────────────────────────────
    bad       = (band == 0) | ~np.isfinite(band)
    band[bad] = np.nan

    if not input_is_db:
        with np.errstate(divide='ignore', invalid='ignore'):
            db_band = np.where(np.isnan(band), np.nan,
                               10.0 * np.log10(band))
    else:
        db_band = band

    is_water = db_band < db_threshold
    vmin     = np.nanpercentile(db_band, vmin_pct)
    vmax     = np.nanpercentile(db_band, vmax_pct)

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    # SWOT bbox overlay
    bbox_lons = [self.bbox['lon_min'], self.bbox['lon_max'],
                 self.bbox['lon_max'], self.bbox['lon_min'],
                 self.bbox['lon_min']]
    bbox_lats = [self.bbox['lat_min'], self.bbox['lat_min'],
                 self.bbox['lat_max'], self.bbox['lat_max'],
                 self.bbox['lat_min']]

    # ── 4. Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    im = ax.imshow(db_band, extent=extent,
                   origin='upper', cmap='gray',
                   vmin=vmin, vmax=vmax, aspect='auto')
    ax.plot(bbox_lons, bbox_lats, 'r-', lw=1.5, label='SWOT bbox')
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04).set_label('Backscatter (dB)', fontsize=9)
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude',  fontsize=9)
    ax.set_title(f'Sentinel-1 backscatter  (p{vmin_pct:.0f}–p{vmax_pct:.0f})',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)

    ax2 = axes[1]
    water_rgba = np.zeros((*db_band.shape, 4), dtype=np.float32)
    water_rgba[ is_water & ~np.isnan(db_band)] = [0.11, 0.44, 0.73, 0.85]
    water_rgba[~is_water & ~np.isnan(db_band)] = [0.85, 0.82, 0.76, 0.60]
    ax2.imshow(db_band, extent=extent, origin='upper', cmap='gray',
               vmin=vmin, vmax=vmax, aspect='auto')
    ax2.imshow(water_rgba, extent=extent, origin='upper', aspect='auto')
    ax2.plot(bbox_lons, bbox_lats, 'r-', lw=1.5, label='SWOT bbox')
    water_pct = np.nansum(is_water) / np.sum(~np.isnan(db_band)) * 100
    ax2.set_title(f'Water mask  (thr={db_threshold} dB → {water_pct:.1f}% water)',
                  fontsize=11, fontweight='bold')
    ax2.set_xlabel('Longitude', fontsize=9)
    ax2.legend(fontsize=9)

    plt.suptitle('Sentinel-1 GRD — GCP-warped backscatter & water detection',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = self.folder + '/_s1_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {out}")