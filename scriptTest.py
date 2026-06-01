# ============================================================
# USE CASE: Compute and plot sig0 point statistics
# ============================================================
import datetime
import numpy as np
import pandas as pd
from load import Loader

# ============================================================
# Configuration
# ============================================================

BBOX = {
    "lon_min": -1.05,
    "lon_max":  1.35,
    "lat_min": 44.00,
    "lat_max": 45.75,
}

DATE_MIN             = datetime.date(2020, 1, 1)
DATE_MAX             = datetime.date(2026, 4, 20)
DOWNLOAD_DIR         = "DownloadStat42"
RESOLUTION           = "100m"
VERSION              = "D"
PASSES               = []
PASSES_EXC           = []

QUALITY_FILTER       = True
QUAL_THRESHOLD       = 1        # 0=good only, 1=good+suspect

STD_PERCENTILE       = 90       # for std map display
MEAN_OUTLIER_NSIGMA  = 2.0      # set to None to skip outlier removal on mean map

USE_LOG_SIG0         = True     # also compute stats on log10(sig0)

STD_THRESHOLD        = None     # None = auto from STD_PERCENTILE_SPIKE
STD_PERCENTILE_SPIKE = 75       # used to auto-compute spike threshold
N_BINS               = 80
VMIN                 = 0.75

PARAM                = 'sig0'

# ============================================================
# Helpers (no changes to load.py)
# ============================================================

def apply_mean_outlier_mask(df, n_sigma):
    """Return boolean mask removing rows where mean deviates > n_sigma from global mean."""
    if n_sigma is None:
        return df['mean'].notna()
    mu  = df['mean'].mean()
    sig = df['mean'].std()
    return df['mean'].notna() & ((df['mean'] - mu).abs() <= n_sigma * sig)


def compute_log_stats(stats_df, param='sig0'):
    """
    Post-process a stats_df to produce log10 equivalents.
    Uses delta method for std propagation: std_log = std / (mean * ln(10))
    Clips mean to 1e-6 to avoid log(0).
    Returns a new dataframe with param set to 'sig0_log10'.
    """
    df = stats_df.copy()
    df['mean'] = np.log10(df['mean'].clip(lower=1e-6))
    df['std']  = df['std'] / (df['mean'].clip(lower=1e-6) * np.log(10))
    df['min']  = np.log10(df['min'].clip(lower=1e-6))
    df['max']  = np.log10(df['max'].clip(lower=1e-6))
    df['param'] = f'{param}_log10'
    return df

# ============================================================
# Main
# ============================================================

def main():
    loader = Loader(
        bbox       = BBOX,
        datemin    = DATE_MIN,
        datemax    = DATE_MAX,
        folder     = DOWNLOAD_DIR,
        resolution = RESOLUTION,
        version    = VERSION,
        passes     = PASSES,
        passesExc  = PASSES_EXC,
    )

    loader.dateSelectFilesandRes()
    print(f"Files found: {len(loader.listFile)}")
    loader.inspect()

    # ── Compute raw sig0 stats ──────────────────────────────────────────────
    stats_df = loader.computePointStatsGen(
        param          = PARAM,
        quality_filter = QUALITY_FILTER,
        qual_threshold = QUAL_THRESHOLD,
    )

    # ── Outlier mask on mean ────────────────────────────────────────────────
    mean_mask = apply_mean_outlier_mask(stats_df, MEAN_OUTLIER_NSIGMA)
    n_removed = (~mean_mask).sum()
    print(f"Mean outliers removed: {n_removed} / {len(stats_df)}")

    # ── Raw sig0 plots ──────────────────────────────────────────────────────
    loader.plot_mean_mapGen(stats_df[mean_mask])   # outlier-filtered mean
    loader.plot_std_mapGen(stats_df)
    loader.plot_frequency_mapGen(stats_df)

    mask_std = stats_df['std'].notna()
    loader.plot_std_mapGenMaskStdOnly(
        stats_df,
        mask           = mask_std,
        std_percentile = STD_PERCENTILE,
        show           = 'std',
    )

    # ── Log10(sig0) stats and plots ─────────────────────────────────────────
    if USE_LOG_SIG0:
        stats_log_df  = compute_log_stats(stats_df, PARAM)
        mean_mask_log = apply_mean_outlier_mask(stats_log_df, MEAN_OUTLIER_NSIGMA)
        n_removed_log = (~mean_mask_log).sum()
        print(f"Log10 mean outliers removed: {n_removed_log} / {len(stats_log_df)}")

        loader.plot_mean_mapGen(stats_log_df[mean_mask_log])
        loader.plot_std_mapGen(stats_log_df)
        loader.plot_frequency_mapGen(stats_log_df)

        mask_std_log = stats_log_df['std'].notna()
        loader.plot_std_mapGenMaskStdOnly(
            stats_log_df,
            mask           = mask_std_log,
            std_percentile = STD_PERCENTILE,
            show           = 'std',
        )

    # ── Water spike threshold + probability ─────────────────────────────────
    if STD_THRESHOLD is None:
        std_threshold = stats_df['std'].quantile(STD_PERCENTILE_SPIKE / 100)
        print(f"Auto-computed std threshold (p{STD_PERCENTILE_SPIKE}): {std_threshold:.4f}")
    else:
        std_threshold = STD_THRESHOLD
        print(f"Using manual std threshold: {std_threshold:.4f}")

    result_df = loader.compute_water_spike_probability(
        stats_df,
        std_threshold = std_threshold,
        n_bins        = N_BINS,
        vmin          = VMIN,
    )


if __name__ == "__main__":
    main()