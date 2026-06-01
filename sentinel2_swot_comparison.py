"""
Sentinel-2 vs SWOT water probability comparison
------------------------------------------------
Add these methods to your existing Loader class.

Dependencies:
    rasterio, numpy, pandas, matplotlib, scipy
    (cartopy optional — graceful fallback if missing)

Usage example:
    loader = Loader(...)
    swot_df = loader.computeWaterProbability(...)        # your existing method

    s2_frac = loader.loadSentinel2Water(
        b3_path = "path/to/B03.tif",   # Green band
        b8_path = "path/to/B08.tif",   # NIR band
        ndwi_threshold = 0.0,          # NDWI > 0 = water
    )

    loader.compareSWOTvsSentinel2(
        swot_df   = swot_df,
        s2_df     = s2_frac,
        swot_thresholds = [0.3, 0.5, 0.7],
    )
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import warnings


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load Sentinel-2 → NDWI → reproject onto SWOT grid
# ─────────────────────────────────────────────────────────────────────────────

def loadSentinel2Water(self,
                       b3_path: str,
                       b8_path: str,
                       ndwi_threshold: float = 0.0,
                       grid_spacing: float = 1 / 500,
                       save_csv: bool = True) -> pd.DataFrame:
    """
    Compute NDWI from raw Sentinel-2 GeoTIFF bands, reproject onto the
    same lon/lat grid used by computeWaterProbability(), and return a
    DataFrame with one row per SWOT grid cell.

    NDWI = (Green - NIR) / (Green + NIR)   [McFeeters 1996]
    Water pixels : NDWI > ndwi_threshold

    Parameters
    ----------
    b3_path         : path to Sentinel-2 Band 3 (Green) GeoTIFF
    b8_path         : path to Sentinel-2 Band 8 (NIR)   GeoTIFF
    ndwi_threshold  : pixels above this are classified as water (default 0.0)
    grid_spacing    : must match the value used in computeWaterProbability()
    save_csv        : write result to <folder>/_sentinel2_water_frac.csv

    Returns
    -------
    pd.DataFrame with columns:
        lon, lat, s2_water_frac, s2_water_px, s2_total_px
    """
    try:
        import rasterio
        from rasterio.windows import from_bounds
        from rasterio.crs import CRS
    except ImportError:
        raise ImportError("rasterio is required:  pip install rasterio")

    # ── 1. Build SWOT target grid first (needed for bbox window) ─────────────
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

    # ── 2. Compute bbox in the native CRS of the JP2 ─────────────────────────
    #    We reproject the bbox corners once, then read only that window.
    with rasterio.open(b3_path) as src:
        src_crs       = src.crs
        src_transform = src.transform
        b3_nodata     = src.nodata
        total_shape   = (src.height, src.width)

        target_crs = CRS.from_epsg(4326)
        need_reproject = (src_crs != target_crs)

        if need_reproject:
            from pyproj import Transformer
            transformer = Transformer.from_crs(
                target_crs, src_crs, always_xy=True)
            # project bbox corners into native CRS to compute window
            xs, ys = transformer.transform(
                [region[0], region[1], region[0], region[1]],
                [region[2], region[2], region[3], region[3]]
            )
            native_left, native_right = min(xs), max(xs)
            native_bottom, native_top = min(ys), max(ys)
            # transformer for pixels → WGS84 later
            px_transformer = Transformer.from_crs(
                src_crs, target_crs, always_xy=True)
        else:
            native_left, native_right   = region[0], region[1]
            native_bottom, native_top   = region[2], region[3]
            px_transformer = None

        # rasterio window from native bbox
        win = from_bounds(native_left, native_bottom,
                          native_right, native_top,
                          src.transform)
        win = win.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height))

        win_h = int(np.ceil(win.height))
        win_w = int(np.ceil(win.width))
        print(f"  Reading window: {win_w} × {win_h} px  "
              f"(full tile: {total_shape[1]} × {total_shape[0]})")
        est_mb = win_h * win_w * 4 * 2 / 1e6   # 2 bands × float32
        print(f"  Estimated RAM for bands: ~{est_mb:.0f} MB")

    # ── 3. Read only the bbox window, process in row-chunks ──────────────────
    CHUNK_ROWS = 512   # tune down to 256 if still OOM

    with rasterio.open(b3_path) as src_b3, rasterio.open(b8_path) as src_b8:
        b8_nodata = src_b8.nodata
        win_transform = src_b3.window_transform(win)
        win_col_off = int(win.col_off)
        win_row_off = int(win.row_off)

        total_water_px = 0
        total_valid_px = 0

        for row_start in range(0, win_h, CHUNK_ROWS):
            row_end = min(row_start + CHUNK_ROWS, win_h)
            chunk_win = rasterio.windows.Window(
                col_off = win_col_off,
                row_off = win_row_off + row_start,
                width   = win_w,
                height  = row_end - row_start,
            )

            b3 = src_b3.read(1, window=chunk_win).astype(np.float32)
            b8 = src_b8.read(1, window=chunk_win).astype(np.float32)

            # nodata mask
            bad = np.zeros(b3.shape, dtype=bool)
            if b3_nodata is not None: bad |= (b3 == b3_nodata)
            if b8_nodata is not None: bad |= (b8 == b8_nodata)
            bad |= (b3 <= 0) | (b8 <= 0)

            # NDWI — only valid pixels
            denom = b3 + b8
            with np.errstate(divide='ignore', invalid='ignore'):
                ndwi = np.where(bad, np.nan, (b3 - b8) / denom)

            is_water = (ndwi > ndwi_threshold)   # False where nan → correct
            is_valid  = ~bad

            total_water_px += int(is_water.sum())
            total_valid_px += int(is_valid.sum())

            # pixel row/col indices in the CHUNK (relative to full raster)
            rows_c, cols_c = np.where(is_valid)
            abs_rows = rows_c + win_row_off + row_start
            abs_cols = cols_c + win_col_off

            # pixel centres in native CRS
            xs_n, ys_n = rasterio.transform.xy(
                src_b3.transform, abs_rows, abs_cols, offset='center'
            )
            xs_n = np.array(xs_n, dtype=np.float64)
            ys_n = np.array(ys_n, dtype=np.float64)

            # to WGS-84
            if need_reproject:
                lons_px, lats_px = px_transformer.transform(xs_n, ys_n)
                lons_px = np.array(lons_px)
                lats_px = np.array(lats_px)
            else:
                lons_px = xs_n
                lats_px = ys_n

            water_vals = is_water[rows_c, cols_c].astype(np.float32)

            # bin into SWOT grid
            lon_idx = np.searchsorted(lon_edges, lons_px, side='right') - 1
            lat_idx = np.searchsorted(lat_edges, lats_px, side='right') - 1
            in_bounds = (
                (lon_idx >= 0) & (lon_idx < n_lon) &
                (lat_idx >= 0) & (lat_idx < n_lat)
            )
            np.add.at(water_count, (lat_idx[in_bounds], lon_idx[in_bounds]),
                      water_vals[in_bounds])
            np.add.at(total_count, (lat_idx[in_bounds], lon_idx[in_bounds]), 1.0)

            # free chunk memory immediately
            del b3, b8, bad, ndwi, is_water, is_valid
            del rows_c, cols_c, xs_n, ys_n, lons_px, lats_px, water_vals
            del lon_idx, lat_idx, in_bounds

            print(f"    chunk rows {row_start:5d}–{row_end:5d} done", end='\r')

    print(f"\n  Sentinel-2 water pixels  : {total_water_px:,} / {total_valid_px:,} "
          f"({100*total_water_px/max(total_valid_px,1):.1f}%)")

    with np.errstate(invalid='ignore'):
        s2_frac = np.where(total_count > 0, water_count / total_count, np.nan)

    lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
    valid = total_count > 0

    result_df = pd.DataFrame({
        'lon':           lons_grid[valid],
        'lat':           lats_grid[valid],
        's2_water_frac': s2_frac[valid],
        's2_water_px':   water_count[valid].astype(int),
        's2_total_px':   total_count[valid].astype(int),
    })

    print(f"  SWOT grid cells covered by Sentinel-2: {len(result_df):,}")
    print(f"  Cells with >50% water (S2):             "
          f"{(result_df['s2_water_frac'] >= 0.5).sum():,}")

    if save_csv:
        out_path = self.folder + '/_sentinel2_water_frac.csv'
        result_df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}")

    return result_df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Compare SWOT vs Sentinel-2
# ─────────────────────────────────────────────────────────────────────────────

def compareSWOTvsSentinel2(self,
                            swot_df: pd.DataFrame,
                            s2_df:   pd.DataFrame,
                            swot_thresholds: list = None,
                            s2_threshold:    float = 0.5,
                            save_prefix:     str   = None) -> pd.DataFrame:
    """
    Merge SWOT water probability with Sentinel-2 water fraction on the shared
    grid, then produce:
        • Panel map   : 3 side-by-side maps (SWOT | S2 | difference)
        • Difference map at each SWOT threshold
        • Confusion matrix + F1 / accuracy stats for each SWOT threshold

    Parameters
    ----------
    swot_df          : output of computeWaterProbability()
    s2_df            : output of loadSentinel2Water()
    swot_thresholds  : list of SWOT probability thresholds to test as "water"
                       default [0.3, 0.5, 0.7]
    s2_threshold     : S2 water fraction threshold for ground-truth binary mask
                       (default 0.5 — majority of pixels in cell are water)
    save_prefix      : prefix for output files; defaults to self.folder

    Returns
    -------
    merged_df : pd.DataFrame with both sources aligned + binary columns
    """
    if swot_thresholds is None:
        swot_thresholds = [0.3, 0.5, 0.7]

    save_prefix = save_prefix or self.folder

    # ── 1. Merge on grid cell ─────────────────────────────────────────────────
    # Round to 8 decimals to avoid float key mismatches
    swot_df = swot_df.copy()
    s2_df   = s2_df.copy()
    for df in (swot_df, s2_df):
        df['lon_r'] = df['lon'].round(8)
        df['lat_r'] = df['lat'].round(8)

    merged = pd.merge(
        swot_df[['lon_r', 'lat_r', 'lon', 'lat', 'water_prob']],
        s2_df  [['lon_r', 'lat_r', 's2_water_frac']],
        on=['lon_r', 'lat_r'],
        how='inner'
    ).drop(columns=['lon_r', 'lat_r'])

    n_shared = len(merged)
    print(f"\nShared grid cells (SWOT ∩ Sentinel-2): {n_shared:,}")
    if n_shared == 0:
        raise ValueError("No overlapping grid cells — check bbox / grid_spacing alignment.")

    # ── 2. Panel map ─────────────────────────────────────────────────────────
    _plot_comparison_panels(merged, swot_thresholds[0], s2_threshold,
                             save_prefix, self)

    # ── 3. Difference maps + confusion matrices for each threshold ────────────
    stats_rows = []
    for thr in swot_thresholds:
        stats = _plot_diff_and_confusion(merged, thr, s2_threshold,
                                          save_prefix, self)
        stats_rows.append(stats)

    # ── 4. Print summary table ────────────────────────────────────────────────
    stats_df = pd.DataFrame(stats_rows)
    print("\n" + "═" * 62)
    print(f"  Confusion-matrix summary  (S2 threshold = {s2_threshold:.0%})")
    print("═" * 62)
    print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("═" * 62)

    out_stats = save_prefix + '/_swot_s2_stats.csv'
    stats_df.to_csv(out_stats, index=False)
    print(f"\nSaved stats → {out_stats}")

    return merged


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Internal plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_ax(fig, pos, use_cartopy):
    """Return a cartopy or plain axes depending on availability."""
    if use_cartopy:
        import cartopy.crs as ccrs
        return fig.add_subplot(*pos, projection=ccrs.PlateCarree())
    return fig.add_subplot(*pos)


def _add_geo_features(ax, use_cartopy):
    if use_cartopy:
        import cartopy.feature as cfeature
        ax.add_feature(cfeature.COASTLINE,  lw=0.5)
        ax.add_feature(cfeature.BORDERS,    lw=0.3, linestyle=':')
        ax.add_feature(cfeature.LAND,       facecolor='#e8e4d8', alpha=0.5)
        ax.add_feature(cfeature.RIVERS,     lw=0.4, edgecolor='steelblue', alpha=0.6)


def _scatter_kw(use_cartopy):
    if use_cartopy:
        import cartopy.crs as ccrs
        return dict(transform=ccrs.PlateCarree())
    return {}


def _try_cartopy():
    try:
        import cartopy.crs  # noqa
        return True
    except ImportError:
        return False


def _plot_comparison_panels(merged, swot_thr, s2_thr, save_prefix, loader):
    """3-panel side-by-side map: SWOT prob | S2 water frac | difference."""
    use_cartopy = _try_cartopy()

    fig = plt.figure(figsize=(18, 6))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.05)

    kw = _scatter_kw(use_cartopy)
    s  = 3   # marker size

    # — Panel 1 : SWOT water probability ————————————————————————————————————
    ax1 = _get_ax(fig, (gs[0],), use_cartopy) if use_cartopy else fig.add_subplot(gs[0])
    _add_geo_features(ax1, use_cartopy)
    sc1 = ax1.scatter(merged['lon'], merged['lat'],
                      c=merged['water_prob'], cmap='Blues',
                      s=s, vmin=0, vmax=1, linewidths=0, alpha=0.9, **kw)
    cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.03, pad=0.04)
    cb1.set_label('Water probability', fontsize=9)
    ax1.set_title('SWOT water probability', fontsize=11, fontweight='bold')

    # — Panel 2 : Sentinel-2 water fraction ——————————————————————————————————
    ax2 = _get_ax(fig, (gs[1],), use_cartopy) if use_cartopy else fig.add_subplot(gs[1])
    _add_geo_features(ax2, use_cartopy)
    sc2 = ax2.scatter(merged['lon'], merged['lat'],
                      c=merged['s2_water_frac'], cmap='Blues',
                      s=s, vmin=0, vmax=1, linewidths=0, alpha=0.9, **kw)
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.03, pad=0.04)
    cb2.set_label('S2 water fraction', fontsize=9)
    ax2.set_title('Sentinel-2 water fraction', fontsize=11, fontweight='bold')

    # — Panel 3 : Raw difference ——————————————————————————————————————————————
    diff = merged['water_prob'] - merged['s2_water_frac']
    lim  = max(abs(diff).max(), 0.01)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    ax3 = _get_ax(fig, (gs[2],), use_cartopy) if use_cartopy else fig.add_subplot(gs[2])
    _add_geo_features(ax3, use_cartopy)
    sc3 = ax3.scatter(merged['lon'], merged['lat'],
                      c=diff, cmap='RdBu', norm=norm,
                      s=s, linewidths=0, alpha=0.9, **kw)
    cb3 = fig.colorbar(sc3, ax=ax3, fraction=0.03, pad=0.04)
    cb3.set_label('SWOT − S2', fontsize=9)
    ax3.set_title('Difference  (SWOT − S2)', fontsize=11, fontweight='bold')

    # annotation
    info = (f"n cells: {len(merged):,}  |  "
            f"mean diff: {diff.mean():.3f}  |  RMSE: {np.sqrt((diff**2).mean()):.3f}")
    fig.text(0.5, 0.01, info, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    fig.suptitle('SWOT vs Sentinel-2 — Water detection comparison',
                 fontsize=13, fontweight='bold', y=1.01)

    out = save_prefix + '/_swot_s2_panel_map.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved panel map → {out}")


def _plot_diff_and_confusion(merged, swot_thr, s2_thr, save_prefix, loader):
    """
    For a given SWOT threshold:
      - binarize both signals
      - plot a 4-colour confusion map (TP/TN/FP/FN)
      - print and return stats
    """
    use_cartopy = _try_cartopy()

    swot_water = merged['water_prob']   >= swot_thr   # bool Series
    s2_water   = merged['s2_water_frac'] >= s2_thr     # bool Series  (ground truth)

    TP = ( swot_water &  s2_water).sum()
    TN = (~swot_water & ~s2_water).sum()
    FP = ( swot_water & ~s2_water).sum()
    FN = (~swot_water &  s2_water).sum()
    n  = len(merged)

    precision  = TP / max(TP + FP, 1)
    recall     = TP / max(TP + FN, 1)
    f1         = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy   = (TP + TN) / n
    iou        = TP / max(TP + FP + FN, 1)   # Jaccard / IoU

    # ── Confusion map ─────────────────────────────────────────────────────────
    # encode: TP=3, TN=0, FP=2, FN=1
    code = np.where(
        swot_water & s2_water,   3,
        np.where(~swot_water & ~s2_water, 0,
        np.where( swot_water & ~s2_water, 2, 1))
    )
    colour_map = {0: '#d4e6b5',   # TN — light green (correct land)
                  1: '#f4a261',   # FN — orange      (missed water)
                  2: '#e63946',   # FP — red         (false water)
                  3: '#1d70bf'}   # TP — blue        (correct water)
    colors = [colour_map[c] for c in code]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # left panel — confusion map
    ax = axes[0]
    if use_cartopy:
        # can't easily use cartopy with per-point colours via scatter without transform
        # fall back to plain for the confusion map
        pass

    for label, col, code_val in [('TN (correct land)', '#d4e6b5', 0),
                                   ('FN (missed water)', '#f4a261', 1),
                                   ('FP (false water)',  '#e63946', 2),
                                   ('TP (correct water)','#1d70bf', 3)]:
        mask = code == code_val
        if mask.any():
            ax.scatter(merged.loc[mask, 'lon'], merged.loc[mask, 'lat'],
                       c=col, s=3, linewidths=0, alpha=0.9, label=f'{label} ({mask.sum():,})')

    ax.legend(loc='lower right', fontsize=8, markerscale=3,
              framealpha=0.85, edgecolor='gray')
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude',  fontsize=9)
    ax.set_title(f'Confusion map  (SWOT thr={swot_thr:.0%} | S2 thr={s2_thr:.0%})',
                 fontsize=11, fontweight='bold')

    # right panel — confusion matrix table
    ax2 = axes[1]
    ax2.axis('off')

    cm_data = np.array([[TP, FN],
                         [FP, TN]])
    cm_labels = [['TP', 'FN'], ['FP', 'TN']]
    cm_colors = [['#1d70bf', '#f4a261'], ['#e63946', '#d4e6b5']]

    table = ax2.table(
        cellText  = [[f'TP\n{TP:,}', f'FN\n{FN:,}'],
                     [f'FP\n{FP:,}', f'TN\n{TN:,}']],
        rowLabels = ['SWOT = Water', 'SWOT = Land'],
        colLabels = ['S2 = Water',   'S2 = Land'],
        cellColours = cm_colors,
        loc='center',
        cellLoc='center'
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
    out = save_prefix + f'/_swot_s2_confusion_{int(swot_thr*100)}pct.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  thr={swot_thr:.0%} → "
          f"Acc={accuracy:.3f}  Prec={precision:.3f}  "
          f"Rec={recall:.3f}  F1={f1:.3f}  IoU={iou:.3f}  "
          f"(TP={TP} TN={TN} FP={FP} FN={FN})")
    print(f"  Saved → {out}")

    return dict(swot_threshold=swot_thr, s2_threshold=s2_thr,
                TP=TP, TN=TN, FP=FP, FN=FN,
                accuracy=accuracy, precision=precision,
                recall=recall, f1=f1, iou=iou, n_cells=n)
