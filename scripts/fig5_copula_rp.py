# -*- coding: utf-8 -*-
"""
fig5_copula_rp.py
==================
Paper Figure 5 鈥?Copula Return Period Acceleration (RCP8.5, 2050-2079)

Layout (2脳2):
  (a) 100-yr RP multiplier map  + (b) lat profile aligned to map
  (c) Basin RP shift: X=hist RP, Y=fut RP (basin median T_fut)
  (d) Joint copula contours for 4 iconic basins' representative pixels
      (quantile space, using CSV copula params directly)
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['mathtext.default'] = 'regular'

# 鈹€鈹€ Font sizes 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FS_PANEL = 12;  FS_LABEL = 8;  FS_TICK = 7;  FS_LEG = 6.5

# 鈹€鈹€ Paths 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BASE = os.environ.get("CRDHE_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
R_DIR    = os.path.join(BASE, "04_Results", "w3_p90")
TAB_DIR  = os.path.join(R_DIR, "02_Tables")
GRID_CSV = os.path.join(R_DIR, "01_Spatial", "07_river_grid_w3p90.csv")
LAND_SHP = os.path.join(BASE, "01_Data_Raw", "ne_110m_land", "ne_110m_land.shp")
FIG_DIR = os.environ.get("CRDHE_FIGURE_DIR", os.path.join(BASE, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

SIZE_MAP = {'L1': 2.0, 'L2': 0.8, 'L3': 0.25, 'L4': 0.10}
TARGET_RPS = [5, 10, 25, 50, 100]
FUT_RCP    = 'rcp8p5'
FUT_Y      = '2050_2079'

# 鈹€鈹€ Unified RP color scheme 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
RP_COLORS = {5: '#e41a1c', 10: '#ff7f00', 25: '#4daf4a', 50: '#377eb8', 100: '#984ea3'}

# 鈹€鈹€ Continent colours 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_CONT_SHORT = {
    'Africa': 'Africa', 'Asia': 'Asia', 'Europe': 'Europe',
    'North America, Central America and the Caribbean': 'N.America',
    'South America': 'S.America',
    'South-West Pacific': 'SW.Pacific',
}
def cont_short(c): return _CONT_SHORT.get(c, c)

# 鈹€鈹€ Projections & Robinson Y 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_PC  = ccrs.PlateCarree()
_ROB = ccrs.Robinson()

def lat_to_rob_y(lats):
    lats = np.asarray(lats, dtype=float)
    ys = np.empty_like(lats)
    for i, lat in enumerate(lats):
        _, y = _ROB.transform_point(0, lat, _PC)
        ys[i] = y
    return ys

LAT_TICKS    = np.array([-60, -30, 0, 30, 60])
LAT_TICK_Y   = lat_to_rob_y(LAT_TICKS)
LAT_TICK_LBL = ['60掳S', '30掳S', '0掳', '30掳N', '60掳N']
ROB_Y_MIN    = lat_to_rob_y([-60])[0]
ROB_Y_MAX    = lat_to_rob_y([90])[0]

def setup_lat_ax(ax):
    ax.set_ylim(ROB_Y_MIN, ROB_Y_MAX)
    ax.set_yticks(LAT_TICK_Y)
    ax.set_yticklabels(LAT_TICK_LBL, fontsize=FS_TICK)
    minor_lats = np.arange(-50, 81, 10)
    ax.yaxis.set_minor_locator(ticker.FixedLocator(lat_to_rob_y(minor_lats)))
    ax.yaxis.set_tick_params(which='minor', length=2, direction='in',
                             color='gray', width=0.5)
    ax.yaxis.set_tick_params(direction='in', labelsize=FS_TICK)

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  COPULA HELPERS (for Panel D 鈥?quantile space, no Gamma needed)
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
def frank_C(u, v, theta):
    if abs(theta) < 1e-10: return u * v
    a = np.exp(-theta * u) - 1.0
    b = np.exp(-theta * v) - 1.0
    c = np.exp(-theta) - 1.0
    return -np.log(1.0 + (a * b) / (c + 1e-300)) / (theta + 1e-300)

def gumbel_C(u, v, theta):
    lu = -np.log(np.clip(u, 1e-15, 1))
    lv = -np.log(np.clip(v, 1e-15, 1))
    return np.exp(- (lu ** theta + lv ** theta) ** (1.0 / theta))

def clayton_C(u, v, theta):
    val = np.clip(u, 1e-15, 1) ** (-theta) + np.clip(v, 1e-15, 1) ** (-theta) - 1
    return np.maximum(val, 1e-15) ** (-1.0 / theta)

COP_C = {'Frank': frank_C, 'Gumbel': gumbel_C, 'Clayton': clayton_C}

def surv_prob_grid(U, V, cop_name, theta):
    C_func = COP_C[cop_name]
    Z = np.zeros_like(U)
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            Z[i, j] = 1.0 - U[i, j] - V[i, j] + C_func(U[i, j], V[i, j], theta)
    return Z

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  LOAD DATA
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("Loading data ...")

grid = pd.read_csv(GRID_CSV, usecols=['pixel_id', 'lat', 'lon', 'rv_level',
                                       'RIVERBASIN', 'CONTINENT'])
grid['sz'] = grid['rv_level'].map(SIZE_MAP).fillna(0.03) * 2/3

print("  Computing Robinson Y ...")
grid['rob_y'] = lat_to_rob_y(grid['lat'].values)

# Per-RP pixel CSVs
rp_dfs = {}
for rp in TARGET_RPS:
    path = os.path.join(TAB_DIR,
                        f"test_copula_pixel_multi_rp_{rp}yr_{FUT_RCP}_{FUT_Y}.csv")
    df = pd.read_csv(path)
    rp_dfs[rp] = df
    print(f"  RP {rp:>3d} yr: {len(df):>7,} px, "
          f"med ratio={df['ratio'].median():.2f}, med T_fut={df['T_fut'].median():.2f}")

# Basin summary (all RPs) 鈥?for Panel C
basin_all = pd.read_csv(os.path.join(TAB_DIR,
    f"test_copula_basin_summary_all_rp_{FUT_RCP}_{FUT_Y}.csv"))
basin_all['T_fut'] = basin_all['rp_target'] / basin_all['med_ratio']
print(f"  Basin summary: {len(basin_all)} rows, "
      f"{basin_all['RIVERBASIN'].nunique()} basins")

CONTS = sorted(grid['CONTINENT'].dropna().unique())
_CM   = plt.cm.get_cmap('tab10', len(CONTS))
CCOL  = {c: _CM(i) for i, c in enumerate(CONTS)}
def ccol(c): return CCOL.get(c, '#888888')
basin_cont = grid.dropna(subset=['RIVERBASIN']).groupby('RIVERBASIN')['CONTINENT'].first()

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  PANEL D: select representative pixels (all data from CSVs, no refit)
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
def _clean_basin_name(name):
    """Strip '(also ...)' suffix from basin names."""
    import re
    return re.sub(r'\s*\(also\s+[^)]*\)', '', str(name)).strip()

print("\n  Selecting representative pixels for Panel D ...")
df100 = rp_dfs[100]

# 鈹€鈹€ Build candidate basin list from Panel C data 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ba100 = basin_all[basin_all['rp_target'] == 100].copy()
basin_px_counts = df100.groupby('RIVERBASIN').size()
ba100['n_pixels'] = ba100['RIVERBASIN'].map(basin_px_counts)

MIN_PX = 10
ba100_valid = ba100[ba100['n_pixels'] >= MIN_PX].copy()
# Clean basin names for display
ba100_valid['basin_short'] = ba100_valid['RIVERBASIN'].apply(_clean_basin_name)
print(f"    Basins with >={MIN_PX} robust pixels: {len(ba100_valid)}")

# Helper: pick representative pixel (robust, closest to basin median ratio)
# Uses basin-level median ratio for display, pixel for copula contours
def _pick_basin_pixel(basin_name, basin_short, basin_med_ratio):
    bdf = df100[(df100['RIVERBASIN'] == basin_name) & (df100['robust'] == True)]
    if len(bdf) == 0:
        print(f"    {basin_short}: no robust pixels, falling back to all")
        bdf = df100[df100['RIVERBASIN'] == basin_name]
        if len(bdf) == 0:
            return None
    med = bdf['ratio'].median()
    idx = (bdf['ratio'] - med).abs().idxmin()
    row = bdf.loc[idx]
    t_fut = 100.0 / basin_med_ratio if basin_med_ratio > 0 else float('inf')
    return {
        'pid': int(row['pixel_id']),
        'short': basin_short,
        'full_name': basin_name,
        'ratio': float(basin_med_ratio),
        't_fut': t_fut,
        'cop': row['copula_best'],
        'theta_h': float(row['theta_hist']),
        'theta_f': float(row['theta_fut']),
        'lam_h': float(row['lam_hist']),
        'lam_f': float(row['lam_fut']),
    }

# 鈹€鈹€ Select 4 basins by criteria (ensuring distinct) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
PIX_D = []
used = set()

# 1. Amazon 鈥?largest basin by spatial extent
amazon_key = 'AMAZON (also AMAZONAS)'
if amazon_key in ba100_valid['RIVERBASIN'].values:
    row_amazon = ba100_valid[ba100_valid['RIVERBASIN'] == amazon_key].iloc[0]
    pix = _pick_basin_pixel(amazon_key, row_amazon['basin_short'],
                            row_amazon['med_ratio'])
    if pix:
        PIX_D.append(pix)
        used.add(amazon_key)

# 2. Max compression 鈥?curve farthest right/down from 1:1 line (highest ratio)
candidates = ba100_valid[~ba100_valid['RIVERBASIN'].isin(used)]
row_max = candidates.loc[candidates['med_ratio'].idxmax()]
pix = _pick_basin_pixel(row_max['RIVERBASIN'], row_max['basin_short'],
                        row_max['med_ratio'])
if pix:
    PIX_D.append(pix)
    used.add(row_max['RIVERBASIN'])

# 3. Min compression 鈥?curve closest to or above 1:1 line (lowest ratio)
candidates = ba100_valid[~ba100_valid['RIVERBASIN'].isin(used)]
row_min = candidates.loc[candidates['med_ratio'].idxmin()]
pix = _pick_basin_pixel(row_min['RIVERBASIN'], row_min['basin_short'],
                        row_min['med_ratio'])
if pix:
    PIX_D.append(pix)
    used.add(row_min['RIVERBASIN'])

# 4. No change 鈥?curve following the diagonal (ratio closest to 1.0)
candidates = ba100_valid[~ba100_valid['RIVERBASIN'].isin(used)]
if len(candidates) > 0:
    row_one = candidates.loc[(candidates['med_ratio'] - 1.0).abs().idxmin()]
    pix = _pick_basin_pixel(row_one['RIVERBASIN'], row_one['basin_short'],
                            row_one['med_ratio'])
    if pix:
        PIX_D.append(pix)
        used.add(row_one['RIVERBASIN'])

# Fallback: fill remaining slots if any criterion failed
if len(PIX_D) < 4:
    for _, row in ba100_valid[~ba100_valid['RIVERBASIN'].isin(used)].iterrows():
        if len(PIX_D) >= 4:
            break
        pix = _pick_basin_pixel(row['RIVERBASIN'], row['basin_short'],
                                row['med_ratio'])
        if pix:
            PIX_D.append(pix)
            used.add(row['RIVERBASIN'])

# Print
for pinfo in PIX_D:
    print(f"    {pinfo['short']}: px={pinfo['pid']}, "
          f"100 yr 鈫?{pinfo['t_fut']:.0f} yr (ratio={pinfo['ratio']:.1f}脳), "
          f"cop={pinfo['cop']}, 胃_h={pinfo['theta_h']:.3f}, 胃_f={pinfo['theta_f']:.3f}")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  DRAW HELPERS
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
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
    gl = ax.gridlines(draw_labels=True,
                      color='#CCCCCC', linewidth=0.4, linestyle='--', zorder=2,
                      xlocs=np.arange(-180, 181, 60),
                      ylocs=np.arange(-60, 91, 30), crs=_PC)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {'size': FS_TICK, 'color': '#504E4C'}
    gl.ylabel_style = {'size': FS_TICK, 'color': '#504E4C'}
    ax.spines['geo'].set_edgecolor('#C8C8C8')
    ax.spines['geo'].set_linewidth(0.5)

def attach_lat_profile(fig, ax_map, gap=0.005, width=0.12):
    fig.canvas.draw()
    pos = ax_map.get_position()
    return fig.add_axes([pos.x1 + gap, pos.y0, width, pos.height])

def add_label(ax, txt, x=-0.02, y=1.04):
    ax.text(x, y, txt, transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  FIGURE
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("\nDrawing figure 5 ...")

FIG_W = 7.08
FIG_H = 6.5
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)

# Map: absolute ~2.4" high
MAP_LEFT = 0.06;  MAP_W = 0.72;  MAP_H = 0.37
MAP_BOT  = 0.62

# 鈹€鈹€ PANEL A: 100 yr RP Multiplier Map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("  Panel A ...")
ax_a = fig.add_axes([MAP_LEFT, MAP_BOT, MAP_W, MAP_H], projection=_ROB)
draw_land(ax_a)

lon = df100['lon'].values; lat = df100['lat'].values
ratio = df100['ratio'].values
sz = df100.merge(grid[['pixel_id', 'sz']], on='pixel_id', how='left')['sz'].values

levels = [1, 2, 5, 10, 20, 50, 100, 200]
norm_map = BoundaryNorm(levels, ncolors=256, clip=True)
cmap_map = plt.get_cmap('YlOrRd')

ax_a.scatter(lon, lat, s=sz, c=ratio, cmap=cmap_map, norm=norm_map,
             transform=_PC, linewidths=0, rasterized=True, zorder=4)
add_label(ax_a, 'a', x=0.0)

fig.canvas.draw()
bb = ax_a.get_position()
cb_w = bb.width * 2/3
cb_l = bb.x0 + (bb.width - cb_w) / 2
cb_ax = fig.add_axes([cb_l, bb.y0 - 0.035 - 0.012, cb_w, 0.012])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_map, cmap=cmap_map),
                  cax=cb_ax, orientation='horizontal')
cb.set_label('100-yr Return period shortening ratio under RCP8.5 (2050鈥?079)', fontsize=FS_TICK)
cb.ax.tick_params(labelsize=FS_TICK - 1)

# 鈹€鈹€ PANEL B: Lat Profile 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("  Panel B ...")
ax_b = attach_lat_profile(fig, ax_a, gap=0.005, width=0.12)

lat_bins = np.arange(-60, 92, 2)
lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
rob_y_centers = lat_to_rob_y(lat_centers)

for rp in TARGET_RPS:
    dfr = rp_dfs[rp].copy()
    dfr['lat_bin'] = pd.cut(dfr['lat'], bins=lat_bins, labels=lat_centers)
    med = dfr.groupby('lat_bin', observed=True)['ratio'].median()
    valid_lat = med.dropna().index.astype(float)
    valid_roby = lat_to_rob_y(valid_lat.values)
    ax_b.plot(med.reindex(valid_lat).values, valid_roby,
              color=RP_COLORS[rp], lw=1.2, label=f'{rp} yr')

setup_lat_ax(ax_b)
ax_b.yaxis.tick_right(); ax_b.yaxis.set_label_position('right')
ax_b.set_ylabel('Latitude', fontsize=FS_LABEL)
ax_b.set_xlabel('')
ax_b.tick_params(labelsize=FS_TICK)  # X and Y same size
ax_b.spines['left'].set_visible(False)
ax_b.spines['top'].set_visible(False)
ax_b.axhline(lat_to_rob_y([0])[0], color='#AAAAAA', lw=0.5, ls='--')
# Legend: no title, position just above equator
eq_y = lat_to_rob_y([0])[0]
# ax_b.legend(fontsize=FS_LEG, frameon=True,
#             framealpha=0.8, edgecolor='none',
#             loc='center right',
#             bbox_to_anchor=(1.0, 0.55))
add_label(ax_b, 'b', x=0.0)


# 鈹€鈹€ PANEL C: Basin RP Shift (from basin_summary, T_fut=rp/med_ratio) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("  Panel C ...")
# Square panel: width = C_W * FIG_W inches, height = C_H * FIG_H inches
# For square: C_H = C_W * FIG_W / FIG_H
C_LEFT = 0.10; C_W = 0.38
C_H = C_W * FIG_W / FIG_H   # 鈮?0.358
C_BOT = 0.07
ax_c = fig.add_axes([C_LEFT, C_BOT, C_W, C_H])

basins = basin_all['RIVERBASIN'].unique()
for basin in basins:
    bdf = basin_all[basin_all['RIVERBASIN'] == basin].sort_values('rp_target')
    if len(bdf) < 2:
        continue
    cont = basin_cont.get(basin, '')
    color = ccol(cont)
    ax_c.plot(bdf['rp_target'].values, bdf['T_fut'].values,
              color=color, lw=0.9, alpha=0.6, zorder=2)

# 1:1 reference line
ax_c.plot([0, 120], [0, 120], 'k--', lw=0.6, alpha=0.5, zorder=1, label='No change')
ax_c.set_xlabel('Historical return period (years)', fontsize=FS_TICK)
ax_c.set_ylabel('Future return period (years)', fontsize=FS_TICK)
ax_c.set_xlim(0, 105)
ax_c.set_ylim(0, 105)
ax_c.set_xticks(TARGET_RPS)
ax_c.set_yticks(TARGET_RPS)
ax_c.tick_params(labelsize=FS_TICK)
ax_c.spines[['top', 'right']].set_visible(False)
ax_c.grid(axis='both', color='#EEEEEE', lw=0.5, zorder=0)
ax_c.set_title('Basin return period shift', fontsize=FS_LABEL, pad=2)
# C label: use MAP_LEFT to align with A label
fig.text(MAP_LEFT, C_BOT + C_H + 0.015, 'c', fontsize=FS_PANEL,
         fontweight='bold', va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))

from matplotlib.patches import Patch
cont_handles = [Line2D([0], [0], color=ccol(c), lw=1.5, label=cont_short(c)) for c in CONTS]
cont_handles.insert(0, Line2D([0], [0], color='k', ls='--', lw=0.6,
                               alpha=0.5, label='No change'))
ax_c.legend(handles=cont_handles, fontsize=FS_LEG - 0.5, loc='upper left',
            frameon=True, framealpha=0.8, edgecolor='none', ncol=2)

# 鈹€鈹€ PANEL D: Copula Contours (quantile space, CSV params only) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("  Panel D ...")

# Panel D: 2脳2 square subpanels forming a big square
# C panel is a square. D should also be a big square of same size.
# Total D width = C_W, total D height = C_H 鈫?each sub = (C_W-gap)/2, (C_H-gap)/2
D_GAP_X = 0.06; D_GAP_Y = 0.07
D_W = (C_W - D_GAP_X) / 2
D_H = (C_H - D_GAP_Y) / 2
D_LEFT = C_LEFT + C_W + 0.10
D_BOT0 = C_BOT
D_BOT1 = D_BOT0 + D_H + D_GAP_Y

def draw_copula_quantile(ax, pix_info):
    """Draw copula RP contours in (u,v) quantile space using CSV params."""
    cop_name = pix_info['cop']
    theta_h  = pix_info['theta_h']
    theta_f  = pix_info['theta_f']
    lam_h    = pix_info['lam_h']
    lam_f    = pix_info['lam_f']

    u_grid = np.linspace(0.01, 0.999, 200)
    v_grid = np.linspace(0.01, 0.999, 200)
    U, V = np.meshgrid(u_grid, v_grid)

    Z_h = surv_prob_grid(U, V, cop_name, theta_h)
    Z_f = surv_prob_grid(U, V, cop_name, theta_f)

    for rp in TARGET_RPS:
        color = RP_COLORS[rp]
        try:
            ax.contour(U, V, Z_h, levels=[1.0 / (lam_h * rp)],
                       colors=[color], linewidths=1.2, linestyles='solid')
        except: pass
        try:
            ax.contour(U, V, Z_f, levels=[1.0 / (lam_f * rp)],
                       colors=[color], linewidths=1.2, linestyles='dashed')
        except: pass

    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.5, 1.0)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title(f"100 yr $\\rightarrow$ {pix_info['t_fut']:.0f} yr\n({pix_info['short']})",
                 fontsize=FS_TICK, pad=2, linespacing=1.2)
    ax.spines[['top', 'right']].set_visible(False)

positions = [
    (D_LEFT,             D_BOT1, D_W, D_H),
    (D_LEFT + D_W + D_GAP_X, D_BOT1, D_W, D_H),
    (D_LEFT,             D_BOT0, D_W, D_H),
    (D_LEFT + D_W + D_GAP_X, D_BOT0, D_W, D_H),
]

for i, pinfo in enumerate(PIX_D[:4]):
    ax_di = fig.add_axes(positions[i])
    draw_copula_quantile(ax_di, pinfo)
    if i >= 2:
        ax_di.set_xlabel('Heatwave severity', fontsize=FS_TICK)
    if i % 2 == 0:
        ax_di.set_ylabel('Drought severity', fontsize=FS_TICK)

# D label: x aligned with D_LEFT, y same as C label
fig.text(D_LEFT - 0.05, C_BOT + C_H + 0.015, 'd', fontsize=FS_PANEL,
         fontweight='bold', va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))

# Panel D legend 鈥?placed to the right of colorbar area, 3 rows
legend_handles = []
for rp in TARGET_RPS:
    legend_handles.append(Line2D([0], [0], color=RP_COLORS[rp], lw=1.2,
                                 label=f'{rp} yr'))
legend_handles.append(Line2D([0], [0], color='grey', lw=1.0, ls='-',
                             label='Historical'))
legend_handles.append(Line2D([0], [0], color='grey', lw=1.0, ls='--',
                             label='Future'))
fig.canvas.draw()
cb_pos = cb_ax.get_position()
fig.legend(handles=legend_handles, fontsize=FS_LEG,
           loc='upper left',
           bbox_to_anchor=(cb_pos.x1 + 0.02, cb_pos.y1 + 0.005),
           frameon=True, framealpha=0.8, edgecolor='none',
           ncol=3)

# 鈹€鈹€ Save 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
out = os.path.join(FIG_DIR, 'fig5_copula_rp')
plt.savefig(out + '.png', dpi=300, bbox_inches='tight')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.close(fig)
print(f"\n鉁?{out}.png / .pdf")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  SUMMARY 鈫?summary_fig5.txt
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
import io
buf = io.StringIO()

buf.write("=" * 72 + "\n")
buf.write(" Figure 5 - Copula Return Period Acceleration\n")
buf.write(f" (RCP8.5, {FUT_Y.replace('_','-')} vs Historical)\n")
buf.write("=" * 72 + "\n\n")
buf.write(f"Target RPs: {TARGET_RPS}\n")
buf.write(f"Total river pixels in grid: {len(grid):,}\n\n")

# 鈹€鈹€ Panel A: 100 yr RP Multiplier Map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("鈹€" * 60 + "\n")
buf.write("Panel A: 100-yr RP Acceleration Ratio Map\n")
buf.write("鈹€" * 60 + "\n")
v = df100['ratio'].dropna()
buf.write(f"  Valid pixels: {len(v):,}\n")
buf.write(f"  Global mean ratio:   {v.mean():.2f}脳\n")
buf.write(f"  Global median ratio: {v.median():.2f}脳\n")
buf.write(f"  Std:                 {v.std():.2f}\n")
buf.write(f"  Range:               [{v.min():.2f}脳, {v.max():.2f}脳]\n")
p10, p25, p75, p90 = v.quantile([0.10, 0.25, 0.75, 0.90])
buf.write(f"  P10={p10:.2f}, P25={p25:.2f}, P75={p75:.2f}, P90={p90:.2f}\n")
buf.write(f"  % accelerated (ratio > 1): {100*(v > 1).mean():.1f}%\n")
if 'robust' in df100.columns:
    n_rob = int(df100['robust'].sum())
    buf.write(f"  Robust (90% CI excl 1.0): {n_rob:,} ({100*n_rob/len(v):.1f}%)\n")
buf.write(f"  Median T_fut for historical 100-yr event: {df100['T_fut'].median():.1f} yr\n")

# 鈹€鈹€ Per-RP Summary Table 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Global Summary per Return Period\n")
buf.write("鈹€" * 60 + "\n")
hdr = f"{'RP':>5s} {'n_valid':>8s} {'med_R':>8s} {'P25':>8s} {'P75':>8s} " \
      f"{'%>1':>6s} {'n_rob':>8s} {'med_Tf':>8s}\n"
buf.write(hdr)
for rp_tgt in TARGET_RPS:
    d = rp_dfs.get(rp_tgt)
    if d is None:
        continue
    n = len(d)
    mr = d['ratio'].median()
    p25, p75 = d['ratio'].quantile([0.25, 0.75])
    pgt1 = 100 * (d['ratio'] > 1).mean()
    nrob = int(d['robust'].sum()) if 'robust' in d.columns else 0
    med_tf = d['T_fut'].median()
    buf.write(f"{rp_tgt:>5d} {n:>8,d} {mr:>8.2f} {p25:>8.2f} {p75:>8.2f} "
              f"{pgt1:>5.0f}% {nrob:>8,d} {med_tf:>8.1f}\n")

# 鈹€鈹€ Panel B: Latitudinal Profile 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel B: Latitudinal Profile (100-yr Ratio)\n")
buf.write("鈹€" * 60 + "\n")
# Compute latitudinal mean from pixel data
lat_bins = np.arange(-90, 91, 1)
lat_centers = lat_bins[:-1] + 0.5
lat_idx = np.digitize(df100['lat'].values, lat_bins) - 1
lat_means = []
for bi, lc in enumerate(lat_centers):
    m = lat_idx == bi
    if m.sum() > 0:
        lat_means.append((lc, float(np.nanmedian(df100.loc[m, 'ratio'])), int(m.sum())))
if lat_means:
    lat_df = pd.DataFrame(lat_means, columns=['lat', 'med_ratio', 'n'])
    mx = lat_df.loc[lat_df['med_ratio'].idxmax()]
    mn = lat_df.loc[lat_df['med_ratio'].idxmin()]
    buf.write(f"  Peak ratio:  {mx['med_ratio']:.2f}脳 @ {mx['lat']:.1f}掳 ({int(mx['n'])} px)\n")
    buf.write(f"  Lowest ratio: {mn['med_ratio']:.2f}脳 @ {mn['lat']:.1f}掳 ({int(mn['n'])} px)\n")
    # Contiguous high-ratio bands
    high_lat = lat_df[lat_df['med_ratio'] > v.median()]
    if not high_lat.empty:
        buf.write(f"  Lat bands > global median ({v.median():.2f}脳): "
                  f"{high_lat['lat'].min():.0f}掳 to {high_lat['lat'].max():.0f}掳\n")

# Per-RP lat peak
buf.write("\n  Per-RP lat peak:\n")
for rp_tgt in TARGET_RPS:
    d = rp_dfs.get(rp_tgt)
    if d is None:
        continue
    lat_idx_rp = np.digitize(d['lat'].values, lat_bins) - 1
    best_ratio, best_lat = 0, 0
    for bi, lc in enumerate(lat_centers):
        m = lat_idx_rp == bi
        if m.sum() >= 5:
            mr = float(np.nanmedian(d.loc[m, 'ratio']))
            if mr > best_ratio:
                best_ratio = mr
                best_lat = lc
    buf.write(f"    {rp_tgt:>3d} yr: peak {best_ratio:.2f}脳 @ {best_lat:.1f}掳\n")

# 鈹€鈹€ Panel C: Basin RP Shift 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel C: Basin-level Return Period Shift\n")
buf.write("鈹€" * 60 + "\n")
buf.write(f"  Basins in summary: {basin_all['RIVERBASIN'].nunique()}\n")

# Top 10 basins (fastest acceleration at 100 yr)
ba100 = basin_all[basin_all['rp_target'] == 100].sort_values('med_ratio', ascending=False)
buf.write("\n  Top 10 basins (100 yr ratio, descending):\n")
for i, (_, row) in enumerate(ba100.head(10).iterrows()):
    cont = basin_cont.get(row['RIVERBASIN'], 'N/A')
    t_fut = row['rp_target'] / row['med_ratio'] if row['med_ratio'] > 0 else np.nan
    buf.write(f"    {i+1:>2}. {str(row['RIVERBASIN'])[:28]:<28s}  "
              f"ratio={row['med_ratio']:.2f}脳 鈫?T_fut={t_fut:.1f} yr  ({cont})\n")

# Continent summary
buf.write("\n  Continent mean 100 yr ratio:\n")
ba100_cont = ba100.copy()
ba100_cont['CONTINENT'] = ba100_cont['RIVERBASIN'].map(basin_cont)
for cont, grp in ba100_cont.groupby('CONTINENT'):
    buf.write(f"    {str(cont)[:30]:<30s}  "
              f"n={len(grp)}, mean_ratio={grp['med_ratio'].mean():.2f}脳, "
              f"median={grp['med_ratio'].median():.2f}脳\n")

# 鈹€鈹€ Panel D: Copula Contours 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel D: Copula Contours (4 Representative Basins)\n")
buf.write("鈹€" * 60 + "\n")
for pinfo in PIX_D[:4]:
    buf.write(f"\n  {pinfo['short']} ({pinfo['full_name']}), pixel {pinfo['pid']}:\n")
    buf.write(f"    Basin median: 100 yr 鈫?{pinfo['t_fut']:.1f} yr  (ratio={pinfo['ratio']:.2f}脳)\n")
    buf.write(f"    Representative pixel: {pinfo['pid']}\n")
    buf.write(f"    Copula family: {pinfo['cop']}\n")
    buf.write(f"    胃 (hist): {pinfo['theta_h']:.4f},  胃 (fut): {pinfo['theta_f']:.4f}\n")
    buf.write(f"    位 (hist): {pinfo['lam_h']:.4f},  位 (fut): {pinfo['lam_f']:.4f}\n")
    # Contour shift direction
    if pinfo['theta_f'] > pinfo['theta_h']:
        buf.write(f"    Dependence: STRENGTHENED (螖胃={pinfo['theta_f']-pinfo['theta_h']:+.4f})\n")
    else:
        buf.write(f"    Dependence: WEAKENED (螖胃={pinfo['theta_f']-pinfo['theta_h']:+.4f})\n")
    if pinfo['lam_f'] > pinfo['lam_h']:
        buf.write(f"    Event rate: INCREASED (螖位={pinfo['lam_f']-pinfo['lam_h']:+.4f})\n")
    else:
        buf.write(f"    Event rate: DECREASED (螖位={pinfo['lam_f']-pinfo['lam_h']:+.4f})\n")

buf.write("\n" + "=" * 72 + "\n")

summary_path = os.path.join(FIG_DIR, 'summary_fig5.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"  Summary -> {summary_path}")
print("DONE")

