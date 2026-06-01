# ============================================================
# USE CASE: Compute and plot sig0 point statistics
# ============================================================
# Configure arguments here
# ============================================================
import datetime
import pandas as pd
from load import Loader          # adjust import path as needed

from sentinel2_swot_comparison import loadSentinel2Water, compareSWOTvsSentinel2
import types
from sentinel1 import loadSentinel1Water, compareSWOTvsSentinel1, compareSig0VsSentinel1,inspectSentinel1,plotSentinel1Map

from flood_analysis import floodExtentWaterFrac, sig0LocalPooling,compareWaterFracVsSentinel2,compareSig0ThresholdVsSentinel2,sig0ThresholdWater

BBOX = {
    "lon_min": -0.380260,
    "lon_max": 0.173295,
    "lat_min": 44.386305,
    "lat_max": 44.715938,
}

DATE_MIN        = datetime.date(2020, 1, 1)
DATE_MAX        = datetime.date(2026, 4, 20)
DOWNLOAD_DIR    = "DownloadStat42"
RESOLUTION      = "100m"        # adjust to your res variable
VERSION         = "D"          # adjust to your ver variable
PASSES          = []
PASSES_EXC      = []

QUALITY_FILTER  = True
QUAL_THRESHOLD  = 1             # 0 = good only, 1 = good + suspect
STD_PERCENTILE  = 90            # for the std map display
PARAM           = 'sig0'

# ============================================================
# Imports
# ============================================================

# Add to config section at the top
STD_THRESHOLD = None        # set manually e.g. 0.5090, or None to auto-compute from STD_PERCENTILE_SPIKE
STD_PERCENTILE_SPIKE = 75   # used to auto-compute threshold if STD_THRESHOLD is None
N_BINS = 80
VMIN   = 0.75


# ============================================================
# Run
# ============================================================
USE_LOG_SIG0       = False    # compute stats on log10(sig0) as well
MEAN_OUTLIER_NSIGMA = 2.0    # remove points where mean deviates > N sigma from global mean
                              # set to None to skip outlier removal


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
    ### METHOD IN OTHER FILES
    loader.loadSentinel2Water    = types.MethodType(loadSentinel2Water,    loader)
    loader.compareSWOTvsSentinel2 = types.MethodType(compareSWOTvsSentinel2, loader)
    loader.compareWaterFracVsSentinel2 = types.MethodType(compareWaterFracVsSentinel2, loader)
    loader.sig0ThresholdWater          = types.MethodType(sig0ThresholdWater, loader)
    loader.compareSig0ThresholdVsSentinel2 = types.MethodType(compareSig0ThresholdVsSentinel2, loader)
    loader.loadSentinel1Water         = types.MethodType(loadSentinel1Water,         loader)
    loader.compareSWOTvsSentinel1     = types.MethodType(compareSWOTvsSentinel1,     loader)
    loader.compareSig0VsSentinel1 = types.MethodType(compareSig0VsSentinel1, loader)
    loader.inspectSentinel1 = types.MethodType(inspectSentinel1, loader)
    loader.plotSentinel1Map = types.MethodType(plotSentinel1Map, loader)
    loader.dateSelectFilesandRes()
    """print(f"Files found: {loader.listFile}")
    loader.inspect()

    # --- Compute stats: raw sig0 ---
    stats_df = loader.computePointStatsGen(
        param          = PARAM,
        quality_filter = QUALITY_FILTER,
        qual_threshold = QUAL_THRESHOLD,
    )

    # --- Optionally compute log10(sig0) stats ---
    if USE_LOG_SIG0:
        stats_log_df = loader.computePointStatsGen(
            param          = 'sig0',
            quality_filter = QUALITY_FILTER,
            qual_threshold = QUAL_THRESHOLD,
            transform      = 'log10',   # assumes your method supports a transform arg
        )

    # --- Outlier mask on mean ---
    def mean_outlier_mask(df, n_sigma):
        if n_sigma is None:
            return df['mean'].notna()
        mu  = df['mean'].mean()
        sig = df['mean'].std()
        return df['mean'].notna() & (df['mean'] - mu).abs() <= n_sigma * sig

    mean_mask     = mean_outlier_mask(stats_df,     MEAN_OUTLIER_NSIGMA)
    if USE_LOG_SIG0:
        mean_mask_log = mean_outlier_mask(stats_log_df, MEAN_OUTLIER_NSIGMA)

    # --- Plot maps: raw sig0 ---
    loader.plot_mean_mapGen(stats_df[mean_mask])
    loader.plot_std_mapGen(stats_df)
    loader.plot_frequency_mapGen(stats_df)

    mask = stats_df['std'].notna()
    loader.plot_std_mapGenMaskStdOnly(
        stats_df,
        mask           = mask,
        std_percentile = STD_PERCENTILE,
        show           = 'std',
    )

    # --- Plot maps: log sig0 ---
    if USE_LOG_SIG0:
        loader.plot_mean_mapGen(stats_log_df[mean_mask_log])
        loader.plot_std_mapGen(stats_log_df)
        loader.plot_frequency_mapGen(stats_log_df)

        mask_log = stats_log_df['std'].notna()
        loader.plot_std_mapGenMaskStdOnly(
            stats_log_df,
            mask           = mask_log,
            std_percentile = STD_PERCENTILE,
            show           = 'std',
        )

    # --- Water spike threshold + probability ---
    if STD_THRESHOLD is None:
        std_threshold = stats_df['std'].quantile(STD_PERCENTILE_SPIKE / 100)
        print(f"Auto-computed std threshold ({STD_PERCENTILE_SPIKE}th percentile): {std_threshold:.4f}")
    else:
        std_threshold = STD_THRESHOLD
        print(f"Using manual std threshold: {std_threshold:.4f}")

    result_df = loader.compute_water_spike_probability(
        stats_df,
        std_threshold = std_threshold,
        n_bins        = N_BINS,
        vmin          = VMIN,
    )
    split_value = loader.plot_sig0_spike_map(
        stats_df,
        #std_threshold=7.9839,   # or leave None to use 
        std_percentile=0.95,
        n_bins=90)"""
    """stats_df = pd.read_csv('DownloadStat42/_point_stats_sig0.csv')
    #outliers = loader.detect_temporal_outliers(
    #    stats_df,file_idx=15, n_std=3,param='sig0')
    result_df = loader.computeWaterProbability(threshold=3.0)

    df_low = loader.plot_water_probability_filtered(result_df, max_prob=0.7)
    water_prob_df = pd.read_csv('DownloadStat42/_water_probability_sig0.csv')
    stats_df      = pd.read_csv('DownloadStat42/_point_stats_sig0.csv')"""

    """split_value = loader.plot_sig0_distributions(
        stats_df,
        #std_threshold=7.9839,   # or leave None to use 
        )"""
    """water_pts, city_road_pts = loader.plot_water_city_map(
        stats_df      = stats_df,
        std_percentile = 95,
        freq_threshold = 90,
    )"""
    """split_value = loader.plot_sig0_spike_mapRework(
        stats_df,
        water_prob=water_prob_df,
        #std_threshold=7.9839,   # or leave None to use 
        std_percentile=0.95,
        n_bins=2000,
    )"""
    """loader.plot_water_prob_masked(
        water_prob_df = water_prob_df,
        stats_df      = stats_df,
        std_percentile = 95)"""
    
    ##CURRENT SWOT vs Sentinel COMP
    """swot_df = loader.computeWaterProbability(threshold=3.0)   # your existing method
    b3_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B03_10m.jp2"
    b8_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B08_10m.jp2"

    s2_df = loader.loadSentinel2Water(
        b3_path=b3_path,
        b8_path=b8_path,
        ndwi_threshold=0.0,   # tweak if your scene has turbid water
    )

    merged = loader.compareSWOTvsSentinel2(
        swot_df=swot_df,
        s2_df=s2_df,
        swot_thresholds=[0.3, 0.5, 0.7],   # all three tested
        s2_threshold=0.5,                   # majority of cell = water
    )
    """

    ### THE UNKILABLE WILL OF 3 AM, an analysis of the data in depth
    loader.inspect()
    #loader.plot_sig0_distributions_all()
    """loader.plot_sig0_map(file_index=40)
    b3_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B03_10m.jp2"
    b8_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B08_10m.jp2"

    s2_df = loader.loadSentinel2Water(
        b3_path=b3_path,
        b8_path=b8_path,
        ndwi_threshold=0.0,   # tweak if your scene has turbid water
    )"""
    sig0_df = loader.sig0ThresholdWater(file_index=40, threshold=2.9)
    #merged = loader.compareSig0ThresholdVsSentinel2(sig0_df, s2_df)
    """import rasterio
    with rasterio.open("./Sentinel/S1A_IW_GRDH_1SDV_20260218T175557_20260218T175622_063277_07F208_6B18_COG.SAFE/measurement/s1a-iw-grd-vv-20260218t175557-20260218t175622-063277-07f208-001-cog.tiff",
    ) as src:
        print("transform:", src.transform)
        print("bounds   :", src.bounds)
        print("crs      :", src.crs)
        print("tags     :", src.tags())
        print("gcps     :", src.gcps)"""

    loader.plotSentinel1Map(
                    tiff_path    = "./Sentinel/S1A_IW_GRDH_1SDV_20260218T175557_20260218T175622_063277_07F208_6B18_COG.SAFE/measurement/s1a-iw-grd-vv-20260218t175557-20260218t175622-063277-07f208-001-cog.tiff",

                     input_is_db =False,
                     vmin_pct= 2.0,
                     vmax_pct= 98.0,
                     db_threshold= 23)

    s1_df = loader.loadSentinel1Water(
    tiff_path    = "./Sentinel/S1A_IW_GRDH_1SDV_20260218T175557_20260218T175622_063277_07F208_6B18_COG.SAFE/measurement/s1a-iw-grd-vv-20260218t175557-20260218t175622-063277-07f208-001-cog.tiff",
    db_threshold = 22.0,
    input_is_db  = False,  # ← change this
    )
    #swot_df = loader.computeWaterProbability(threshold=3.0)

    
    merged = loader.compareSig0VsSentinel1(
        sig0_df         = sig0_df,
        s1_df           = s1_df,
        sig0_thresholds = [0.3, 0.5, 0.7],
        s1_threshold    = 0.5,
    )

    """loader.floodExtentWaterFrac = types.MethodType(floodExtentWaterFrac, loader)
    loader.sig0LocalPooling     = types.MethodType(sig0LocalPooling, loader)

    # Method 1 — pick any file by index
    wf_df = loader.floodExtentWaterFrac(file_index=40, water_frac_threshold=0.5)
    b3_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B03_10m.jp2"
    b8_path="./Sentinel/S2C_MSIL2A_20260218T105111_N0512_R051_T30TYQ_20260218T145711.SAFE/GRANULE/L2A_T30TYQ_A007600_20260218T105835/IMG_DATA/R10m/T30TYQ_20260218T105111_B08_10m.jp2"
    s2_df = loader.loadSentinel2Water(
        b3_path=b3_path,
        b8_path=b8_path,
        ndwi_threshold=0.0,   # tweak if your scene has turbid water
    )

    merged = loader.compareWaterFracVsSentinel2(
        wf_df=wf_df,
        s2_df=s2_df,
        swot_thresholds=[0.3, 0.5, 0.7],   # all three tested
        s2_threshold=0.5,
    )  

    # Method 2 — try a few neighbourhood sizes
    pool_df = loader.sig0LocalPooling(file_index=40, n_pixels=3)  # 7×7 window
    pool_df = loader.sig0LocalPooling(file_index=40, n_pixels=5)  # 11×11 window
    pool_df = loader.sig0LocalPooling(file_index=40, n_pixels=15)  # 11×11 window"""

if __name__ == "__main__":
    main()
"""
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
    print(f"Files found: {loader.listFile}")
    loader.inspect()

    # --- Compute stats ---

    stats_df=pd.read_csv('DownloadStat42/_point_stats_sig0.csv')
    # --- Plot maps ---
    loader.plot_mean_mapGen(stats_df)
    loader.plot_std_mapGen(stats_df)
    loader.plot_frequency_mapGen(stats_df)

    # --- Filtered std map (mask out NaN std, highlight top percentile) ---
    mask = stats_df['std'].notna()
    loader.plot_std_mapGenMaskStdOnly(
        stats_df,
        mask           = mask,
        std_percentile = STD_PERCENTILE,
        show           = 'std',
    )
    # Add to main() after the existing plot block

    # --- Water spike threshold + probability ---
    if STD_THRESHOLD is None:
        std_threshold = stats_df['std'].quantile(STD_PERCENTILE_SPIKE / 100)
        print(f"Auto-computed std threshold ({STD_PERCENTILE_SPIKE}th percentile): {std_threshold:.4f}")
    else:
        std_threshold = STD_THRESHOLD
        print(f"Using manual std threshold: {std_threshold:.4f}")

        
    split_value = loader.plot_sig0_spike_map(
        stats_df,
        #std_threshold=7.9839,   # or leave None to use 
        std_percentile=0.95,
        n_bins=90
    )"""

