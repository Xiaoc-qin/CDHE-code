# -*- coding: utf-8 -*-
"""
fig3_future_projections.py
===========================
Paper Figure 3 鈥?Future CRDHE Projections (w3/p90)

Layout (4 rows, 7 panels):
  Row 1: (a) Duration time series    (b) Frequency time series
  Row 2: (c) HW intensity ts         (d) Drought intensity ts
  Row 3: (e) First-year 鈮?6wk map    (f) First-year 鈮?2wk map
  Row 4: (g) Bivariate 螖 intensity   (h) Latitudinal profile of 螖 (4 RCPs)

Style references:
  - Time series: 41467_2025_66868_Fig3_HTML (a,b)
  - Maps E/F:    41467_2025_66868_Fig4_HTML (b)
  - Map G:       multiVarMap2 bivariate palette (same as fig2)
"""
import os, warnings
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import BoundaryNorm, Normalize
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import rankdata

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['mathtext.default'] = 'regular'

# 鈹€鈹€ Font sizes 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FS_PANEL = 12;  FS_LABEL = 8;  FS_TICK = 7;  FS_LEG = 6

# 鈹€鈹€ Paths 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BASE = os.environ.get("CRDHE_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ANNUAL_DIR = os.path.join(BASE, "02_Data_Interim", "w3_p90", "05_annual_metrics")
R_DIR      = os.path.join(BASE, "04_Results", "w3_p90")
GRID_CSV   = os.path.join(R_DIR, "01_Spatial", "07_river_grid_w3p90.csv")
LAND_SHP   = os.path.join(BASE, "01_Data_Raw", "ne_110m_land", "ne_110m_land.shp")
FIG_DIR = os.environ.get("CRDHE_FIGURE_DIR", os.path.join(BASE, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

MODELS = ['gfdl', 'hadgem', 'ipsl', 'miroc', 'noresm']
RCPS   = ['rcp2p6', 'rcp4p5', 'rcp6p0', 'rcp8p5']
RCP_LABELS = {'rcp2p6': 'RCP2.6', 'rcp4p5': 'RCP4.5',
              'rcp6p0': 'RCP6.0', 'rcp8p5': 'RCP8.5'}
RCP_COLORS = {'rcp2p6': '#1f77b4', 'rcp4p5': '#ff7f0e',
              'rcp6p0': '#d62728', 'rcp8p5': '#8b0000'}

# 鈹€鈹€ Intensity colours (multiVarMap2 palette #9) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_pal9 = np.array([[233,231,242],[78,174,209],[223,78,167],[37,19,139]]) / 255.
HW_COL  = mpl.colors.to_hex(_pal9[1])
DRO_COL = mpl.colors.to_hex(_pal9[2])

# 鈹€鈹€ GCM marker styles for strip plots 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
GCM_MARKERS = {'gfdl': ('^', '#1f77b4'), 'hadgem': ('o', '#ff7f0e'),
               'ipsl': ('s', '#d62728'), 'miroc': ('*', '#9467bd'),
               'noresm': ('D', '#8c564b')}
GCM_LABELS  = {'gfdl': 'GFDL', 'hadgem': 'HadGEM', 'ipsl': 'IPSL',
               'miroc': 'MIROC', 'noresm': 'NorESM'}

# ==============================================================================
# SECTION 1: TIME SERIES DATA
# ==============================================================================
print("=" * 60)
print("Loading annual metrics for time series ...")

# Variables to extract: (feature_name, label, unit). Int_* are mean event intensities.
TS_VARS = [
    ('Dur_C',       'Duration',          'weeks yr-1'),
    ('Freq_C',      'Frequency',         'events yr-1'),
    ('Int_H',       'Heatwave intensity','degC'),
    ('Int_D',       'Drought intensity', 'm3 s-1'),
]

ANOMALY_VARS = {'Int_H', 'Int_D'}
BASELINE_START = 1979
BASELINE_END   = 2005

def load_annual_global_mean(nc_path, var_name):
    """Compute annual global mean of `var_name`, ignoring -1 sentinels."""
    ds = xr.open_dataset(nc_path)
    if var_name == 'Int_H':
        dur = ds['Dur_C'].values.astype(np.float32)
        cum = ds['Cum_Int_C_H'].values.astype(np.float32)
        data = np.full_like(cum, np.nan, dtype=np.float32)
        np.divide(cum, dur, out=data, where=dur > 0)
    elif var_name == 'Int_D':
        dur = ds['Dur_C'].values.astype(np.float32)
        cum = ds['Cum_Int_C_D'].values.astype(np.float32)
        data = np.full_like(cum, np.nan, dtype=np.float32)
        np.divide(cum, dur, out=data, where=dur > 0)
    else:
        data = ds[var_name].values.astype(np.float32)   # (n_years, n_pix)
    years = ds['year'].values
    ds.close()
    data[data == -1] = np.nan
    data[data < 0] = np.nan
    annual_mean = np.nanmean(data, axis=1)    # (n_years,)
    return years, annual_mean

def baseline_mean(years, values, start=BASELINE_START, end=BASELINE_END):
    """Mean over the historical baseline period available in a time series."""
    mask = (years >= start) & (years <= end)
    if not np.any(mask):
        return np.nan
    return np.nanmean(values[mask])

def plot_values(var_name, years, values):
    """Use absolute anomalies for intensity panels without changing event thresholds."""
    if var_name not in ANOMALY_VARS:
        return values
    base = baseline_mean(years, values)
    return values - base

# Load historical
hist_file = os.path.join(ANNUAL_DIR, "05_annual_E2O_hist.nc")
hist_ts = {}
for vn, vl, vu in TS_VARS:
    yrs, vals = load_annual_global_mean(hist_file, vn)
    hist_ts[vn] = (yrs, vals)
    print(f"  E2O_hist {vl}: {yrs[0]}-{yrs[-1]}, mean={np.nanmean(vals):.3f} {vu}")

# Load GCM 脳 RCP
gcm_ts = {}   # {var: {rcp: {model: (years, vals)}}}
for vn, vl, vu in TS_VARS:
    gcm_ts[vn] = {}
    for rcp in RCPS:
        gcm_ts[vn][rcp] = {}
        for model in MODELS:
            nc_file = os.path.join(ANNUAL_DIR, f"05_annual_{model}_{rcp}.nc")
            yrs, vals = load_annual_global_mean(nc_file, vn)
            gcm_ts[vn][rcp][model] = (yrs, vals)

print("  All GCM脳RCP loaded.\n")

# ==============================================================================
# SECTION 2: FIRST-YEAR DATA (Maps E & F)
# ==============================================================================
print("Computing first-year maps ...")
grid = pd.read_csv(GRID_CSV)
SIZE_MAP = {'L1': 2.0, 'L2': 0.8, 'L3': 0.25, 'L4': 0.10}
grid['sz'] = grid['rv_level'].map(SIZE_MAP).fillna(0.03)

# pixel_id 鈫?NC index mapping
ds_check = xr.open_dataset(os.path.join(ANNUAL_DIR, f"05_annual_{MODELS[0]}_rcp8p5.nc"))
nc_land_pixels = ds_check['land_pixel'].values
ds_check.close()
pid_to_idx = {pid: i for i, pid in enumerate(nc_land_pixels)}

def find_first_year_ge(nc_path, threshold):
    ds = xr.open_dataset(nc_path)
    dur_c = ds['Dur_C'].values.copy()
    years = ds['year'].values
    ds.close()
    dur_c = np.where(dur_c == -1, 0, dur_c)
    exceeded = dur_c >= threshold
    first_idx = np.argmax(exceeded, axis=0)
    ever = np.any(exceeded, axis=0)
    first_year = np.full(dur_c.shape[1], np.nan, dtype=np.float32)
    first_year[ever] = years[first_idx[ever]]
    return first_year

def compute_ensemble_first_year(threshold):
    results = []
    for model in MODELS:
        nc = os.path.join(ANNUAL_DIR, f"05_annual_{model}_rcp8p5.nc")
        results.append(find_first_year_ge(nc, threshold))
    stacked = np.stack(results, axis=0)
    return np.nanmedian(stacked, axis=0)

fy_26 = compute_ensemble_first_year(26)
fy_52 = compute_ensemble_first_year(52)

def map_to_grid(fy_arr):
    vals = np.full(len(grid), np.nan, dtype=np.float32)
    for i, pid in enumerate(grid['pixel_id'].values):
        nc_idx = pid_to_idx.get(pid)
        if nc_idx is not None:
            vals[i] = fy_arr[nc_idx]
    return vals

fy26_grid = map_to_grid(fy_26)
fy52_grid = map_to_grid(fy_52)

n26 = np.sum(np.isfinite(fy26_grid))
n52 = np.sum(np.isfinite(fy52_grid))
print(f"  >=26 wk: {n26:,} pixels ({n26/len(grid)*100:.1f}%)")
print(f"  >=52 wk: {n52:,} pixels ({n52/len(grid)*100:.1f}%)")

# ==============================================================================
# SECTION 3: BIVARIATE 螖 INTENSITY DATA (Map G)
# ==============================================================================
print("\nComputing model-relative 螖 intensity ...")

def model_spatial_intensity_delta(nc_path, fut_start=2050, fut_end=2079):
    """Per-pixel future minus model-historical mean intensity for one model run."""
    ds = xr.open_dataset(nc_path)
    years = ds['year'].values
    land_pixels = ds['land_pixel'].values
    hist_mask = (years >= BASELINE_START) & (years <= BASELINE_END)
    fut_mask = (years >= fut_start) & (years <= fut_end)
    dur = ds['Dur_C'].values.astype(np.float32)

    out = {}
    for suffix in ('H', 'D'):
        cum = ds[f'Cum_Int_C_{suffix}'].values.astype(np.float32)
        intensity = np.full_like(cum, np.nan, dtype=np.float32)
        np.divide(cum, dur, out=intensity, where=dur > 0)
        intensity[intensity == -1] = np.nan
        intensity[intensity < 0] = np.nan
        hist_mean = np.nanmean(intensity[hist_mask, :], axis=0)
        fut_mean = np.nanmean(intensity[fut_mask, :], axis=0)
        out[suffix] = fut_mean - hist_mean

    ds.close()
    return land_pixels, out['H'], out['D']

def ensemble_spatial_intensity_delta(rcp):
    """Median model-relative intensity anomaly mapped to the river grid."""
    delta_H_models = []
    delta_D_models = []
    land_pixels_ref = None

    for model in MODELS:
        nc_file = os.path.join(ANNUAL_DIR, f"05_annual_{model}_{rcp}.nc")
        land_pixels, delta_H, delta_D = model_spatial_intensity_delta(nc_file)
        if land_pixels_ref is None:
            land_pixels_ref = land_pixels
        delta_H_models.append(delta_H)
        delta_D_models.append(delta_D)

    delta_H_ens = np.nanmedian(np.stack(delta_H_models, axis=0), axis=0)
    delta_D_ens = np.nanmedian(np.stack(delta_D_models, axis=0), axis=0)
    delta_df = pd.DataFrame({
        'pixel_id': land_pixels_ref,
        'delta_H': delta_H_ens,
        'delta_D': delta_D_ens,
    })
    return grid[['pixel_id', 'lat', 'lon', 'sz']].merge(
        delta_df, on='pixel_id', how='left')

def latitudinal_delta_profile(delta_grid, lat_template):
    """Mean model-relative intensity anomaly by 1-degree latitude band."""
    prof = delta_grid[['lat', 'delta_H', 'delta_D']].copy()
    prof['lat_center_deg'] = np.floor(prof['lat'].astype(float)) + 0.5
    prof = prof.groupby('lat_center_deg', as_index=False).agg(
        delta_H_mean=('delta_H', 'mean'),
        delta_D_mean=('delta_D', 'mean'),
    )
    return lat_template[['lat_center_deg']].merge(
        prof, on='lat_center_deg', how='left')

# Model-relative intensity anomaly for all RCPs; panel G uses RCP8.5.
lat_hist = pd.read_csv(os.path.join(R_DIR, "02_Tables", "08_table_latitudinal.csv"))
spatial_delta = {}
lat_delta = {}
for rcp in RCPS:
    spatial_delta[rcp] = ensemble_spatial_intensity_delta(rcp)
    lat_delta[rcp] = latitudinal_delta_profile(spatial_delta[rcp], lat_hist)

biv = spatial_delta['rcp8p5']
biv_valid = biv.dropna(subset=['delta_H', 'delta_D'])
print(f"  Bivariate 螖 pixels: {len(biv_valid):,}")

# ==============================================================================
# SECTION 4: BIVARIATE COLORS (same as fig2)
# ==============================================================================
N_BIV = 10
_corners = _pal9.copy()
biv_grid = np.zeros((N_BIV, N_BIV, 3))
for i in range(N_BIV):
    for j in range(N_BIV):
        fi = i / (N_BIV - 1)
        fj = j / (N_BIV - 1)
        c = (_corners[0] * (1-fi) * (1-fj) +
             _corners[1] * (1-fi) * fj +
             _corners[2] * fi * (1-fj) +
             _corners[3] * fi * fj)
        biv_grid[i, j] = c

def bivariate_color(hw_val, dro_val, vmax_h, vmax_d):
    ci = int(np.clip(hw_val / vmax_h * (N_BIV - 1), 0, N_BIV - 1))
    cj = int(np.clip(dro_val / vmax_d * (N_BIV - 1), 0, N_BIV - 1))
    return biv_grid[cj, ci]

# ==============================================================================
# SECTION 5: DRAW FIGURE
# ==============================================================================
print("\nDrawing figure 3 ...")

_PC  = ccrs.PlateCarree()
_ROB = ccrs.Robinson()

FIG_W = 7.08
FIG_H = 11.5
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)

# Panel letter labels at fixed fig x-positions for alignment
LABEL_X_LEFT  = 0.02   # left column labels (a,c,e,g,h)
LABEL_X_RIGHT = 0.52   # right column labels (b,d,f)

def add_label(ax, letter, x=-0.02, y=1.02, fig_x=None):
    """Place label.  If fig_x is given, use figure x for alignment."""
    if fig_x is not None:
        bbox = ax.get_position()
        fig_y = bbox.y1 + 0.005
        fig.text(fig_x, fig_y, letter, fontsize=FS_PANEL,
                 fontweight='bold', va='bottom', ha='left')
    else:
        ax.text(x, y, letter, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight='bold', va='bottom', ha='right')

def draw_land(ax):
    ax.set_facecolor('#DAEEF5')
    ax.set_extent([-180, 180, -60, 90], crs=_PC)
    try:
        import geopandas as gpd
        gdf = gpd.read_file(LAND_SHP)
        ax.add_geometries(gdf.geometry, crs=_PC,
                          facecolor='#F2EFE9', edgecolor='#B0A899',
                          linewidth=0.3, zorder=1)
    except Exception:
        ax.add_feature(cfeature.LAND, facecolor='#F2EFE9',
                       edgecolor='#B0A899', linewidth=0.3, zorder=1)
    gl = ax.gridlines(draw_labels=False,
                      color='#CCCCCC', linewidth=0.3, linestyle='--', zorder=2)
    ax.spines['geo'].set_edgecolor('#C8C8C8')
    ax.spines['geo'].set_linewidth(0.5)

# 鈹€鈹€ Layout coordinates 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
TS_H  = 0.105     # each time-series panel height
MAP_H = 0.155     # each map row height
GAP   = 0.032     # vertical gap between rows

R1_B = 1 - 0.03 - TS_H                  # row 1 top
R2_B = R1_B - GAP - TS_H                # row 2
R3_B = R2_B - GAP*1.3 - MAP_H           # row 3 (maps)
R4_B = R3_B - GAP*1.1 - MAP_H           # row 4 (map G + lat profile)

# Map geometry
MAP_L  = 0.04
MAP_MW = 0.44
MAP_PAIR_GAP = 0.06

# TS pair widths sized to fill exactly one map column width (MAP_MW=0.44)
TS_BP_GAP = 0.005
TS_W  = 0.28
BP_W  = MAP_MW - TS_W - TS_BP_GAP  # = 0.155
TS_L  = MAP_L   # left edge aligned with map

# 鈹€鈹€ Historical GCM spread (for shading) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€


# 鈹€鈹€ Panels A鈥揇: Time Series 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
panels_cfg = [
    (R1_B, 0, 'Dur_C',       'Duration',          r'weeks yr$^{-1}$', 'a'),
    (R1_B, 1, 'Freq_C',      'Frequency',         r'events yr$^{-1}$', 'b'),
    (R2_B, 0, 'Int_H',       '螖 heatwave intensity','掳C',        'c'),
    (R2_B, 1, 'Int_D',       '螖 drought intensity', r'm$^3$ s$^{-1}$', 'd'),
]

for row_bot, col_idx, vn, vlabel, vunit, pletter in panels_cfg:
    left = MAP_L + col_idx * (MAP_MW + MAP_PAIR_GAP)
    # Main time series axes
    ax_ts = fig.add_axes([left, row_bot, TS_W, TS_H])
    # Boxplot axes (right side, flush with map right edge)
    ax_bp = fig.add_axes([left + TS_W + TS_BP_GAP, row_bot, BP_W, TS_H])


    # Historical E2O line
    yrs_h, vals_h = hist_ts[vn]
    vals_h_plot = plot_values(vn, yrs_h, vals_h)
    ax_ts.plot(yrs_h, vals_h_plot, color='black', lw=1.5, label='Historical', zorder=5)

    # RCP ensemble lines + shading
    for rcp in RCPS:
        gcm_data = gcm_ts[vn][rcp]
        # Align all GCMs to common years
        all_years = sorted(set.union(*[set(gcm_data[m][0]) for m in MODELS]))
        all_years = np.array(all_years)
        # Only future years (>2005)
        fut_mask = all_years > 2005
        fut_years = all_years[fut_mask]

        gcm_matrix = np.full((len(MODELS), len(fut_years)), np.nan)
        for mi, m in enumerate(MODELS):
            y, v = gcm_data[m]
            v_plot = plot_values(vn, y, v)
            for yi, yr in enumerate(fut_years):
                idx = np.where(y == yr)[0]
                if len(idx):
                    gcm_matrix[mi, yi] = v_plot[idx[0]]

        median_line = np.nanmedian(gcm_matrix, axis=0)
        lo = np.nanmin(gcm_matrix, axis=0)
        hi = np.nanmax(gcm_matrix, axis=0)

        col = RCP_COLORS[rcp]
        ax_ts.fill_between(fut_years, lo, hi, color=col, alpha=0.12)
        ax_ts.plot(fut_years, median_line, color=col, lw=1.2,
                   label=RCP_LABELS[rcp])

        # Individual GCM dotted lines
        for mi, m in enumerate(MODELS):
            ax_ts.plot(fut_years, gcm_matrix[mi], color=col,
                       lw=0.3, ls=':', alpha=0.5)

    if vn in ANOMALY_VARS:
        ax_ts.axhline(0, color='0.55', lw=0.5, ls='--', zorder=0)

    ax_ts.set_ylabel('')
    ax_ts.text(0.5, 1, f'{vlabel} ({vunit})', transform=ax_ts.transAxes,
              fontsize=FS_LABEL, ha='center', va='top', color='black')
    ax_ts.tick_params(labelsize=FS_TICK)
    ax_ts.spines[['top', 'right']].set_visible(False)
    ax_ts.set_xlim(1975, 2082)
    # Only show xlabel on bottom row of time series
    if pletter in ('c', 'd'):
        ax_ts.set_xlabel('Year', fontsize=FS_LABEL)
    else:
        ax_ts.set_xlabel('')
        ax_ts.set_xticklabels([])
    lbl_x = LABEL_X_LEFT if col_idx == 0 else LABEL_X_RIGHT
    add_label(ax_ts, pletter, fig_x=lbl_x)

    # Legend only on panel a
    if pletter == 'a':
        ax_ts.legend(fontsize=FS_LEG, loc='upper left', frameon=True,
                     framealpha=0, edgecolor='none', ncol=1,
                     bbox_to_anchor=(0, 0.90))

    # 鈹€鈹€ Boxplot: 2050鈥?079 averages 鈹€鈹€
    ax_bp.set_xlim(-0.5, len(RCPS) - 0.5)
    if vn in ANOMALY_VARS:
        ax_bp.axhline(0, color='0.55', lw=0.5, ls='--', zorder=0)
    for ri, rcp in enumerate(RCPS):
        gcm_data = gcm_ts[vn][rcp]
        gcm_means = []
        for m in MODELS:
            y, v = gcm_data[m]
            v_plot = plot_values(vn, y, v)
            mask = (y >= 2050) & (y <= 2079)
            if mask.sum() > 0:
                gcm_means.append(np.nanmean(v_plot[mask]))

        col = RCP_COLORS[rcp]
        if gcm_means:
            med = np.median(gcm_means)
            q1, q3 = np.percentile(gcm_means, [25, 75])
            vmin_bp, vmax_bp = np.min(gcm_means), np.max(gcm_means)
            # Light box (IQR)
            ax_bp.fill_between([ri-0.25, ri+0.25], q1, q3,
                               color=col, alpha=0.15, edgecolor='none')
            ax_bp.plot([ri-0.25, ri+0.25], [q1, q1], color=col, lw=0.5)
            ax_bp.plot([ri-0.25, ri+0.25], [q3, q3], color=col, lw=0.5)
            # Median horizontal line
            ax_bp.plot([ri-0.25, ri+0.25], [med, med],
                       color=col, lw=1.5, solid_capstyle='round')
            # Whiskers
            ax_bp.plot([ri, ri], [vmin_bp, q1], color=col, lw=0.5)
            ax_bp.plot([ri, ri], [q3, vmax_bp], color=col, lw=0.5)
            ax_bp.plot([ri-0.12, ri+0.12], [vmin_bp, vmin_bp], color=col, lw=0.5)
            ax_bp.plot([ri-0.12, ri+0.12], [vmax_bp, vmax_bp], color=col, lw=0.5)
            # GCM markers
            for mi, m in enumerate(MODELS):
                mk, _ = GCM_MARKERS[m]
                y_m, v_m = gcm_data[m]
                v_m_plot = plot_values(vn, y_m, v_m)
                mask_m = (y_m >= 2050) & (y_m <= 2079)
                if mask_m.sum() > 0:
                    val = np.nanmean(v_m_plot[mask_m])
                    ax_bp.scatter(ri, val, marker=mk, s=8,
                                 facecolors='none', edgecolors=col,
                                 linewidth=0.4, zorder=4)

    ax_bp.set_xticks(range(len(RCPS)))
    if pletter in ('c', 'd'):
        ax_bp.set_xticklabels([RCP_LABELS[r] for r in RCPS],
                              fontsize=FS_TICK, rotation=90)
    else:
        ax_bp.set_xticklabels([])
    ax_bp.tick_params(axis='y', labelsize=FS_TICK)
    ax_bp.spines[['top', 'right']].set_visible(False)
    ax_bp.set_ylim(ax_ts.get_ylim())
    ax_bp.yaxis.set_visible(False)

    # GCM legend only on first panel's strip
    if pletter == 'a':
        for m in MODELS:
            mk, mc = GCM_MARKERS[m]
            ax_bp.scatter([], [], marker=mk, facecolors='none',
                         edgecolors='#666', linewidth=0.5, s=8,
                         label=GCM_LABELS[m])
        ax_bp.legend(fontsize=FS_LEG - 0.5, loc='upper left',
                     frameon=True, framealpha=0, edgecolor='none',
                     handletextpad=0.3, borderpad=0.3)

# 鈹€鈹€ Panels E & F: First-Year Maps 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
grid['sz_map'] = grid['sz'] * 2 / 3

# Unified color range for E and F
all_fy = np.concatenate([fy26_grid[np.isfinite(fy26_grid)],
                         fy52_grid[np.isfinite(fy52_grid)]])
fy_vmin = np.nanmin(all_fy)         # actual min (~1976)
fy_vmax = np.nanmax(all_fy)
fy_cmap = plt.cm.RdYlGn_r.copy()
fy_norm = Normalize(vmin=fy_vmin, vmax=fy_vmax)

CB_LABELS_EF = {
    'e': 'Semi-permanent state (鈮?6 weeks) start year under RCP8.5',
    'f': 'Permanent state (鈮?2 weeks) start year under RCP8.5',
}

for mi, (fy_data, threshold, pletter) in enumerate([
    (fy26_grid, 26, 'e'),
    (fy52_grid, 52, 'f'),
]):
    ax_m = fig.add_axes([MAP_L + mi * (MAP_MW + MAP_PAIR_GAP), R3_B,
                         MAP_MW, MAP_H], projection=_ROB)
    draw_land(ax_m)

    valid = np.isfinite(fy_data)
    if valid.sum() > 0:
        sc = ax_m.scatter(grid.loc[valid, 'lon'].values,
                          grid.loc[valid, 'lat'].values,
                          s=grid.loc[valid, 'sz_map'].values,
                          c=fy_data[valid], cmap=fy_cmap, norm=fy_norm,
                          transform=_PC, linewidths=0, rasterized=True, zorder=4)
        cb = fig.colorbar(sc, ax=ax_m, orientation='horizontal',
                          shrink=0.60, pad=0.03, aspect=25)
        cb.set_label(CB_LABELS_EF[pletter], fontsize=FS_TICK)
        cb.ax.tick_params(labelsize=FS_TICK - 1)
    lbl_x = LABEL_X_LEFT if mi == 0 else LABEL_X_RIGHT
    add_label(ax_m, pletter, fig_x=lbl_x)
    n_val = valid.sum()
    print(f"  Map {pletter}: {n_val:,} pixels ({n_val/len(grid)*100:.1f}%)")

    # Inset histogram of first-year distribution (colored by map cmap)
    ax_hist = ax_m.inset_axes([0.02, 0.05, 0.25, 0.30])
    yr_vals = fy_data[np.isfinite(fy_data)]
    if len(yr_vals) > 0:
        bins = np.arange(int(np.nanmin(yr_vals)), int(np.nanmax(yr_vals))+2, 5)
        n_h, b_h, patches = ax_hist.hist(yr_vals, bins=bins, edgecolor='none', alpha=0.8)
        for patch, left_edge in zip(patches, b_h[:-1]):
            mid = left_edge + 2.5
            patch.set_facecolor(fy_cmap(fy_norm(mid)))
    ax_hist.set_xlabel('Year', fontsize=FS_TICK - 1.5, labelpad=1)
    ax_hist.set_ylabel('Grid cell count', fontsize=FS_TICK - 1.5, labelpad=1)
    ax_hist.tick_params(labelsize=FS_TICK - 2, length=2, pad=1)
    ax_hist.spines[['top', 'right']].set_visible(False)
    ax_hist.patch.set_alpha(0.7)

# 鈹€鈹€ Panel G: Bivariate 螖 Map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BIV_MAP_W = 0.58;  BIV_MAP_L = MAP_L
ax_g = fig.add_axes([BIV_MAP_L, R4_B, BIV_MAP_W, MAP_H], projection=_ROB)
draw_land(ax_g)

# Bivariate range for LEGEND (absolute scale)
vmax_dH = np.ceil(biv_valid['delta_H'].quantile(0.99) * 2) / 2
vmax_dD = np.ceil(biv_valid['delta_D'].quantile(0.99))
vmax_dH = max(vmax_dH, 0.5)
vmax_dD = max(vmax_dD, 10)

# Use quantile normalization (same as fig2 multiVarMap2)
_atla = _pal9.copy()
dH_arr = np.clip(biv_valid['delta_H'].values, 0, None)
dD_arr = np.clip(biv_valid['delta_D'].values, 0, None)
mask_biv = np.isfinite(dH_arr) & np.isfinite(dD_arr)
nA = np.zeros_like(dH_arr); nB = np.zeros_like(dD_arr)
nA[mask_biv] = (rankdata(dH_arr[mask_biv]) - 1) / max(mask_biv.sum() - 1, 1)
nB[mask_biv] = (rankdata(dD_arr[mask_biv]) - 1) / max(mask_biv.sum() - 1, 1)
nA = np.clip(nA, 0, 1); nB = np.clip(nB, 0, 1)
delta_colors = (nA[:,None] *  nB[:,None] * _atla[3]
              + nA[:,None] * (1-nB[:,None]) * _atla[1]
              + (1-nA[:,None]) *  nB[:,None] * _atla[2]
              + (1-nA[:,None]) * (1-nB[:,None]) * _atla[0])
delta_colors[~mask_biv] = [0.85, 0.85, 0.85]
delta_colors = np.clip(delta_colors, 0, 1)

ax_g.scatter(biv_valid['lon'].values, biv_valid['lat'].values,
             s=biv_valid['sz'].values * 2/3, c=delta_colors,
             transform=_PC, linewidths=0, rasterized=True, zorder=4)
ax_g.set_title('RCP8.5 螖 intensity (2050鈥?079 minus model baseline)',
               fontsize=FS_LABEL, pad=3)
add_label(ax_g, 'g', fig_x=LABEL_X_LEFT)

# Bivariate legend (screenshot-style: 0-based)
ax_leg = ax_g.inset_axes([0.02, 0.05, 0.18, 0.38])
ax_leg.imshow(biv_grid, extent=[0, N_BIV, 0, N_BIV],
              origin='lower', aspect='auto', interpolation='nearest')
ax_leg.set_xticks(np.linspace(0, N_BIV, 5))
ax_leg.set_xticklabels([f'{v:.1f}' for v in np.linspace(0, vmax_dH, 5)],
                       fontsize=FS_TICK - 1.5)
ax_leg.set_yticks(np.linspace(0, N_BIV, 5))
ax_leg.set_yticklabels([f'{v:.0f}' for v in np.linspace(0, vmax_dD, 5)],
                       fontsize=FS_TICK - 1.5)
ax_leg.set_xlabel('Heatwave (掳C)', fontsize=FS_TICK - 1)
ax_leg.set_ylabel(r'Drought (m$^3$ s$^{-1}$)', fontsize=FS_TICK - 1)
ax_leg.tick_params(length=2, pad=1)

# 鈹€鈹€ Panels H1/H2: Lat profiles (two columns: HW and Drought) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def lat_to_rob_y(lats):
    lats = np.asarray(lats, dtype=float)
    ys = np.empty_like(lats)
    for i, lat in enumerate(lats):
        _, y = _ROB.transform_point(0, lat, _PC)
        ys[i] = y
    return ys

lat_bins = lat_hist['lat_center_deg'].values
rob_y = lat_to_rob_y(lat_bins)
LAT_TICKS = np.array([-60, -30, 0, 30, 60])
LAT_TICK_Y = lat_to_rob_y(LAT_TICKS)
ROB_Y_LO, ROB_Y_HI = lat_to_rob_y([-60])[0], lat_to_rob_y([90])[0]

LAT_L = BIV_MAP_L + BIV_MAP_W + 0.04;  LAT_COL_W = 0.12

# H1: 螖 Heatwave
ax_h1 = fig.add_axes([LAT_L, R4_B, LAT_COL_W, MAP_H])
for rcp in RCPS:
    dH = lat_delta[rcp]['delta_H_mean'].values
    ax_h1.plot(dH, rob_y, color=RCP_COLORS[rcp], lw=1.0)
ax_h1.axvline(0, color='#CCC', lw=0.5, ls='--', zorder=0)
ax_h1.set_yticks(LAT_TICK_Y)
ax_h1.set_yticklabels([])
ax_h1.set_ylim(ROB_Y_LO, ROB_Y_HI)
ax_h1.yaxis.set_visible(False)
ax_h1.spines['right'].set_visible(False)
ax_h1.set_xlabel('')
# Only 2 xticks + unit after last
x_hi_h1 = np.ceil(max(np.nanmax(dH_all) for dH_all in
    [lat_delta[r]['delta_H_mean'].values for r in RCPS]))
ax_h1.set_xticks([0, round(x_hi_h1)])
ax_h1.set_xticklabels(['0', f'{round(x_hi_h1):.0f} 掳C'],
                       fontsize=FS_TICK, color=HW_COL)
ax_h1.tick_params(axis='x', colors=HW_COL)
ax_h1.spines['bottom'].set_color(HW_COL)
ax_h1.spines[['top','left']].set_visible(False)
add_label(ax_h1, 'h', fig_x=LABEL_X_LEFT + BIV_MAP_W + 0.02)

# H2: 螖 Drought
ax_h2 = fig.add_axes([LAT_L + LAT_COL_W + 0.01, R4_B, LAT_COL_W, MAP_H])
for rcp in RCPS:
    dD = lat_delta[rcp]['delta_D_mean'].values
    ax_h2.plot(dD, rob_y, color=RCP_COLORS[rcp], lw=1.2, label=RCP_LABELS[rcp])
ax_h2.axvline(0, color='#CCC', lw=0.5, ls='--', zorder=0)
ax_h2.set_yticks(LAT_TICK_Y)
ax_h2.set_yticklabels([])
ax_h2.set_ylim(ROB_Y_LO, ROB_Y_HI)
ax_h2.set_xlabel('')
# Only 2 xticks + unit
x_hi_h2 = np.ceil(max(np.nanmax(dD_all) for dD_all in
    [lat_delta[r]['delta_D_mean'].values for r in RCPS]) / 100) * 100
ax_h2.set_xticks([0, int(x_hi_h2)])
ax_h2.set_xticklabels(['0', f'{int(x_hi_h2)} m$^3$ s$^{{-1}}$'],
                       fontsize=FS_TICK, color=DRO_COL)
ax_h2.tick_params(axis='x', colors=DRO_COL)
ax_h2.spines['bottom'].set_color(DRO_COL)
ax_h2.spines[['top','left']].set_visible(False)
# Y-axis on right for both H panels
ax_h2.yaxis.tick_right()
ax_h2.yaxis.set_label_position('right')
ax_h2.yaxis.set_ticklabels(['60掳S','30掳S','0掳','30掳N','60掳N'], fontsize=FS_TICK)
ax_h2.set_ylabel('Latitude', fontsize=FS_TICK, labelpad=1)
ax_h2.legend(fontsize=FS_LEG-0.5, loc='upper right', frameon=True,
             framealpha=0, edgecolor='none')

# 鈹€鈹€ Save 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
out = os.path.join(FIG_DIR, 'fig3_future_projections')
plt.savefig(out + '.png', dpi=300, bbox_inches='tight')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.close(fig)
print(f"\n鉁?Saved: {out}.png / .pdf")

# ==============================================================================
# SECTION 6: SUMMARY 鈫?summary_fig3.txt
# ==============================================================================
import io
buf = io.StringIO()

buf.write("=" * 72 + "\n")
buf.write(" Figure 3 - Future CRDHE Projections (w3/p90)\n")
buf.write("=" * 72 + "\n\n")
buf.write(f"GCMs: {', '.join(MODELS)}\n")
buf.write(f"RCPs: {', '.join(RCP_LABELS[r] for r in RCPS)}\n")
buf.write(f"Total river pixels: {len(grid):,}\n\n")

# 鈹€鈹€ Panels A鈥揇: Time Series 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("鈹€" * 60 + "\n")
buf.write("Panels A-D: Time Series\n")
buf.write("鈹€" * 60 + "\n")
for vn, vl, vu in TS_VARS:
    yrs_h, vals_h = hist_ts[vn]
    summary_label = 'Delta heatwave intensity' if vn == 'Int_H' else (
        'Delta drought intensity' if vn == 'Int_D' else vl)
    hist_mean = baseline_mean(yrs_h, vals_h)
    buf.write(f"\n  {summary_label} ({vu}):\n")
    if vn in ANOMALY_VARS:
        buf.write(f"    Historical baseline (1979-2005) set to: 0.0000\n")
        buf.write(f"    Raw E2O historical mean: {hist_mean:.4f} {vu}\n")
    else:
        buf.write(f"    Historical (1979-2005) mean: {hist_mean:.4f}\n")
    for rcp in RCPS:
        gcm_data = gcm_ts[vn][rcp]
        # early (2006-2035), mid (2036-2065), late (2050-2079)
        for period_name, py1, py2 in [("early 2006-2035", 2006, 2035),
                                       ("mid   2036-2065", 2036, 2065),
                                       ("late  2050-2079", 2050, 2079)]:
            fut_means = []
            for m in MODELS:
                y, v = gcm_data[m]
                v_eval = plot_values(vn, y, v)
                mask = (y >= py1) & (y <= py2)
                if mask.sum() > 0:
                    fut_means.append(np.nanmean(v_eval[mask]))
            if fut_means:
                ens_med = np.median(fut_means)
                ens_iqr = np.percentile(fut_means, 75) - np.percentile(fut_means, 25)
                if vn in ANOMALY_VARS:
                    buf.write(f"    {RCP_LABELS[rcp]} {period_name}: "
                              f"median anomaly={ens_med:+.4f} "
                              f"(GCM IQR={ens_iqr:.4f})\n")
                else:
                    change = ens_med - hist_mean
                    pct_change = change / hist_mean * 100 if hist_mean != 0 else np.nan
                    buf.write(f"    {RCP_LABELS[rcp]} {period_name}: "
                              f"median={ens_med:.4f} (delta={change:+.4f}, {pct_change:+.1f}%, "
                              f"GCM IQR={ens_iqr:.4f})\n")

# 鈹€鈹€ Panels E & F: First-Year Maps 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panels E & F: First-Year Cumulative Duration Maps\n")
buf.write("鈹€" * 60 + "\n")
for label, fy_data, thresh in [('Panel E (>=26 wk)', fy26_grid, 26),
                                ('Panel F (>=52 wk)', fy52_grid, 52)]:
    v = fy_data[np.isfinite(fy_data)]
    n = len(v)
    pct = n / len(grid) * 100
    buf.write(f"\n  {label}:\n")
    buf.write(f"    Pixels reaching threshold: {n:,} / {len(grid):,} ({pct:.1f}%)\n")
    if n > 0:
        buf.write(f"    Year range: {v.min():.0f}-{v.max():.0f}\n")
        buf.write(f"    Median: {np.median(v):.0f}, Mean: {np.mean(v):.1f}\n")
        buf.write(f"    P10: {np.percentile(v, 10):.0f}, P90: {np.percentile(v, 90):.0f}\n")
        for yr_cut in [2020, 2030, 2050]:
            n_early = np.sum(v <= yr_cut)
            buf.write(f"    Pixels <= {yr_cut}: {n_early:,} ({n_early/n*100:.1f}%)\n")

    # Basin breakdown
    basin_fy = grid[['RIVERBASIN', 'CONTINENT']].copy()
    basin_fy['fy'] = fy_data
    basin_means = basin_fy.groupby('RIVERBASIN')['fy'].median().dropna().sort_values()
    top10 = basin_means.head(10)
    buf.write(f"\n    Top 10 earliest basins (median first year):\n")
    for i, (basin, yr) in enumerate(top10.items()):
        cont = grid.loc[grid['RIVERBASIN'] == basin, 'CONTINENT'].iloc[0]
        buf.write(f"      {i+1:>2}. {basin[:25]:<25s} {yr:.0f}  ({cont})\n")

# 鈹€鈹€ Panel G: Bivariate 螖 Intensity 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel G: Bivariate 螖 Intensity (model-relative, RCP8.5)\n")
buf.write("鈹€" * 60 + "\n")
buf.write(f"  Valid pixels: {len(biv_valid):,}\n")
for label, col, unit in [("Delta Heatwave intensity", "delta_H", "degC"),
                          ("Delta Drought intensity",  "delta_D", "m3 s-1")]:
    v = biv_valid[col].values
    fin = v[np.isfinite(v)]
    buf.write(f"\n  {label} ({unit}):\n")
    buf.write(f"    Mean:   {np.mean(fin):.4f}\n")
    buf.write(f"    Median: {np.median(fin):.4f}\n")
    buf.write(f"    Std:    {np.std(fin):.4f}\n")
    buf.write(f"    Range:  [{np.min(fin):.4f}, {np.max(fin):.4f}]\n")
    buf.write(f"    % increase (>0): {100*(fin > 0).mean():.1f}%\n")

# 鈹€鈹€ Panel H: Latitudinal Profile 螖 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel H: Latitudinal 螖 Intensity Profile (model-relative, 4 RCPs)\n")
buf.write("鈹€" * 60 + "\n")
for rcp in RCPS:
    prof = lat_delta[rcp]
    for var_label, col, unit in [
        ("Heatwave intensity", "delta_H_mean", "degC"),
        ("Drought intensity",  "delta_D_mean", "m3 s-1")]:
        delta = prof[col].values
        buf.write(f"  {RCP_LABELS[rcp]} 螖{var_label}: "
                  f"mean={np.nanmean(delta):+.4f} {unit}, "
                  f"max={np.nanmax(delta):+.4f} {unit}\n")

buf.write("\n" + "=" * 72 + "\n")

summary_path = os.path.join(FIG_DIR, 'summary_fig3.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"  Summary -> {summary_path}")
print("DONE")

