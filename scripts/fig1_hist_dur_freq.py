# -*- coding: utf-8 -*-
"""
fig1_hist_dur_freq.py
======================
Paper Figure 1 鈥?Historical CRDHE Duration & Frequency (1979鈥?005, w3/p90)

Layout (modelled on 41467_2025_66868 Fig 1):
  Row 1: (a) Duration spatial map   (b) Duration latitude profile
  Row 2: (c) Frequency spatial map   (d) Frequency latitude profile
  Horizontal colorbar beneath each map (2/3 width, centred).

Both rows share the same sequential colormap (deep Reds).
Latitude profiles: Robinson Y aligned with map; scatter in map colours + mean.
Double-column figure (180 mm 鈮?7.08 in), Nature-style font sizes.
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['mathtext.default'] = 'regular'

# 鈹€鈹€ Font sizes (double-column paper figure) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FS_PANEL = 12        # panel label  (a, b, c, d)
FS_LABEL = 8         # axis label
FS_TICK  = 7         # tick label
FS_CBAR  = 7         # colorbar label / tick

# 鈹€鈹€ Figure geometry 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FIG_W = 7.08         # 180 mm  (double-column)
FIG_H = 6.2          # reduced height 鈥?tighter two-panel layout

# 鈹€鈹€ Paths 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BASE = os.environ.get("CRDHE_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
R_DIR    = os.path.join(BASE, "04_Results", "w3_p90")
GRID_CSV = os.path.join(R_DIR, "01_Spatial", "07_river_grid_w3p90.csv")
FREQ_CSV = os.path.join(R_DIR, "01_Spatial", "08_spatial_mean_freq.csv")
DUR_CSV  = os.path.join(R_DIR, "01_Spatial", "08_spatial_mean_dur.csv")
LAT_CSV  = os.path.join(R_DIR, "02_Tables",  "08_table_latitudinal.csv")
LAND_SHP = os.path.join(BASE, "01_Data_Raw", "ne_110m_land", "ne_110m_land.shp")
FIG_DIR = os.environ.get("CRDHE_FIGURE_DIR", os.path.join(BASE, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# 鈹€鈹€ Load & merge 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("Loading data ...")
grid = pd.read_csv(GRID_CSV)
freq = pd.read_csv(FREQ_CSV)[['pixel_id', 'mn_freq']]
dur  = pd.read_csv(DUR_CSV)[['pixel_id',  'mn_dur']]
lat_t = pd.read_csv(LAT_CSV)

df = grid.merge(freq, on='pixel_id').merge(dur, on='pixel_id')
print(f"  Merged pixels: {len(df):,}")

# scatter size by river level
SIZE_MAP = {'L1': 2.0, 'L2': 0.8, 'L3': 0.25, 'L4': 0.10}
df['sz'] = df['rv_level'].map(SIZE_MAP).fillna(0.03)

# 鈹€鈹€ Robinson projected Y 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_ROB = ccrs.Robinson()
_PC  = ccrs.PlateCarree()

def lat_to_rob_y(lats):
    """Convert geographic latitudes to Robinson projected Y coordinates."""
    lats = np.asarray(lats, dtype=float)
    ys = np.empty_like(lats)
    for i, lat in enumerate(lats):
        _, y = _ROB.transform_point(0, lat, _PC)
        ys[i] = y
    return ys

print("  Computing Robinson Y ...")
df['rob_y'] = lat_to_rob_y(df['lat'].values)

LAT_TICKS    = np.array([-60, -30, 0, 30, 60])
LAT_TICK_Y   = lat_to_rob_y(LAT_TICKS)
LAT_TICK_LBL = ['60掳S', '30掳S', '0掳', '30掳N', '60掳N']
ROB_Y_MIN    = lat_to_rob_y([-60])[0]
ROB_Y_MAX    = lat_to_rob_y([90])[0]

# 鈹€鈹€ Common colormap (deeper Reds) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_base = plt.get_cmap('Reds')
CMAP = LinearSegmentedColormap.from_list(
    'paper_reds', _base(np.linspace(0.18, 1.0, 256)))

def make_levels(col, n_steps=10):
    """Equal-interval levels from 0鈫?9th percentile."""
    vmax = df[col].quantile(0.99)
    raw  = vmax / n_steps
    mag  = 10 ** np.floor(np.log10(raw + 1e-15))
    step = np.ceil(raw / mag * 2) / 2 * mag
    step = max(step, 1e-6)
    return np.arange(0, vmax + step, step)


# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  HELPERS
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
def draw_land(ax):
    """Draw ocean/land background matching copula map style."""
    ax.set_facecolor('#DAEEF5')                       # ocean
    ax.set_extent([-180, 180, -60, 90], crs=_PC)
    # Try natural-earth shapefile for crisp land boundaries
    try:
        import geopandas as gpd
        gdf = gpd.read_file(LAND_SHP)
        ax.add_geometries(gdf.geometry, crs=_PC,
                          facecolor='#F2EFE9', edgecolor='#B0A899',
                          linewidth=0.3, zorder=1)
    except Exception:
        ax.add_feature(cfeature.LAND, facecolor='#F2EFE9',
                       edgecolor='#B0A899', linewidth=0.3, zorder=1)
    # gridlines with labels
    gl = ax.gridlines(draw_labels=True,
                      color='#CCCCCC', linewidth=0.4, linestyle='--', zorder=2,
                      xlocs=np.arange(-180, 181, 60),
                      ylocs=np.arange(-60, 91, 30),
                      crs=_PC)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {'size': FS_TICK, 'color': '#504E4C'}
    gl.ylabel_style = {'size': FS_TICK, 'color': '#504E4C'}
    ax.spines['geo'].set_edgecolor('#C8C8C8')
    ax.spines['geo'].set_linewidth(0.5)


def setup_lat_ax(ax):
    ax.set_ylim(ROB_Y_MIN, ROB_Y_MAX)
    ax.set_yticks(LAT_TICK_Y)
    ax.set_yticklabels(LAT_TICK_LBL, fontsize=FS_TICK)
    minor_lats = np.arange(-50, 81, 10)
    ax.yaxis.set_minor_locator(ticker.FixedLocator(lat_to_rob_y(minor_lats)))
    ax.yaxis.set_tick_params(which='minor', length=2, direction='in',
                             color='gray', width=0.5)
    ax.yaxis.set_tick_params(direction='in', labelsize=FS_TICK)


def add_label(ax, txt, x=-0.02, y=1.04):
    ax.text(x, y, txt, transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))


# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  HELPER: attach lat profile axes aligned to a Robinson map axes
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
def attach_lat_profile(fig, ax_map, gap=0.005, width=0.12):
    """Create a profile axes whose Y span exactly matches the rendered map."""
    fig.canvas.draw()                    # resolve Robinson layout
    pos = ax_map.get_position()          # actual Bbox after rendering
    return fig.add_axes([pos.x1 + gap, pos.y0, width, pos.height])


def attach_cbar(fig, ax_map, shrink=2/3, gap=0.035, height=0.012):
    """Horizontal colorbar axes centred below the rendered map."""
    fig.canvas.draw()
    pos = ax_map.get_position()
    cbar_w = pos.width * shrink
    cbar_left = pos.x0 + (pos.width - cbar_w) / 2
    return fig.add_axes([cbar_left, pos.y0 - gap - height, cbar_w, height])


# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  BUILD FIGURE
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("Drawing figure ...")

fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)

# 鈹€鈹€ Layout constants 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
MAP_LEFT = 0.06
MAP_W    = 0.72
MAP_H    = 0.40

ROW1_BOT = 0.55
ROW2_BOT = 0.08

# 鈹€鈹€ Create map axes only (profiles & colorbars attached after draw) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_a = fig.add_axes([MAP_LEFT, ROW1_BOT, MAP_W, MAP_H],
                    projection=ccrs.Robinson())
ax_c = fig.add_axes([MAP_LEFT, ROW2_BOT, MAP_W, MAP_H],
                    projection=ccrs.Robinson())

# 鈹€鈹€ Row 1: Duration 鈥?draw map first 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
col_dur = 'mn_dur'
lev_dur = make_levels(col_dur)
norm_dur = BoundaryNorm(lev_dur, ncolors=CMAP.N, clip=True)

draw_land(ax_a)
sc1 = ax_a.scatter(df['lon'], df['lat'], s=df['sz'], c=df[col_dur],
                   cmap=CMAP, norm=norm_dur,
                   transform=_PC, linewidths=0, rasterized=True, zorder=4)
add_label(ax_a, 'a')

# 鈹€鈹€ Row 2: Frequency 鈥?draw map first 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
col_freq = 'mn_freq'
lev_freq = make_levels(col_freq)
norm_freq = BoundaryNorm(lev_freq, ncolors=CMAP.N, clip=True)

draw_land(ax_c)
sc2 = ax_c.scatter(df['lon'], df['lat'], s=df['sz'], c=df[col_freq],
                   cmap=CMAP, norm=norm_freq,
                   transform=_PC, linewidths=0, rasterized=True, zorder=4)
add_label(ax_c, 'c')

# 鈹€鈹€ Now attach profiles & colorbars (position derived from rendered maps) 鈹€鈹€鈹€鈹€

# Row 1 profile
ax_b = attach_lat_profile(fig, ax_a)
xlo1 = max(0, df[col_dur].quantile(0.02) * 0.8)
xhi1 = df[col_dur].quantile(0.98) * 1.05
ax_b.scatter(df[col_dur], df['rob_y'], c=df[col_dur],
             cmap=CMAP, norm=norm_dur,
             alpha=0.20, s=0.5, linewidths=0)
lt1 = lat_t.dropna(subset=['dur_mean'])
lt1_y = lat_to_rob_y(lt1['lat_center_deg'].values)
ax_b.plot(lt1['dur_mean'], lt1_y, 'k-', lw=1.2, zorder=5)
ax_b.set_xlim(xlo1, xhi1)
setup_lat_ax(ax_b)
ax_b.spines['left'].set_visible(False)
ax_b.spines['top'].set_visible(False)
ax_b.yaxis.tick_right(); ax_b.yaxis.set_label_position('right')
ax_b.set_ylabel('Latitude', fontsize=FS_LABEL)
ax_b.set_xlabel('')
ax_b.xaxis.set_tick_params(labelsize=FS_TICK)
ax_b.axhline(lat_to_rob_y([0])[0], color='#AAAAAA', lw=0.5, ls='--')
#add_label(ax_b, 'b', x=0.05, y=0.97)
add_label(ax_b, 'b')
# Row 1 colorbar
ax_cb1 = attach_cbar(fig, ax_a)
cb1 = fig.colorbar(sc1, cax=ax_cb1, orientation='horizontal',
                   ticks=lev_dur[::2])
cb1.ax.set_xticklabels([f'{v:.1f}' if v < 10 else f'{v:.0f}'
                         for v in lev_dur[::2]], fontsize=FS_CBAR)
cb1.ax.tick_params(length=2, width=0.5, labelsize=FS_CBAR, direction='out')
cb1.set_label(r'Average duration (weeks yr$^{-1}$)', fontsize=FS_LABEL, labelpad=-2)

# Row 2 profile
ax_d = attach_lat_profile(fig, ax_c)
xlo2 = max(0, df[col_freq].quantile(0.02) * 0.8)
xhi2 = df[col_freq].quantile(0.98) * 1.05
ax_d.scatter(df[col_freq], df['rob_y'], c=df[col_freq],
             cmap=CMAP, norm=norm_freq,
             alpha=0.20, s=0.5, linewidths=0)
lt2 = lat_t.dropna(subset=['freq_mean'])
lt2_y = lat_to_rob_y(lt2['lat_center_deg'].values)
ax_d.plot(lt2['freq_mean'], lt2_y, 'k-', lw=1.2, zorder=5)
ax_d.set_xlim(xlo2, xhi2)
setup_lat_ax(ax_d)
ax_d.spines['left'].set_visible(False)
ax_d.spines['top'].set_visible(False)
ax_d.yaxis.tick_right(); ax_d.yaxis.set_label_position('right')
ax_d.set_ylabel('Latitude', fontsize=FS_LABEL)
ax_d.set_xlabel('')
ax_d.xaxis.set_tick_params(labelsize=FS_TICK)
ax_d.axhline(lat_to_rob_y([0])[0], color='#AAAAAA', lw=0.5, ls='--')
add_label(ax_d, 'd')

# Row 2 colorbar
ax_cb2 = attach_cbar(fig, ax_c)
cb2 = fig.colorbar(sc2, cax=ax_cb2, orientation='horizontal',
                   ticks=lev_freq[::2])
cb2.ax.set_xticklabels([f'{v:.2g}' for v in lev_freq[::2]], fontsize=FS_CBAR)
cb2.ax.tick_params(length=2, width=0.5, labelsize=FS_CBAR, direction='out')
cb2.set_label(r'Average frequency (events yr$^{-1}$)', fontsize=FS_LABEL, labelpad=-2)

# 鈹€鈹€ Save 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
out = os.path.join(FIG_DIR, 'fig1_hist_dur_freq')
plt.savefig(out + '.png', dpi=300, bbox_inches='tight')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.close(fig)
print(f"  -> {out}.png / .pdf")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  SUMMARY 鈫?summary_fig1.txt
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
import io
buf = io.StringIO()

buf.write("=" * 72 + "\n")
buf.write(" Figure 1 - Historical CRDHE Duration & Frequency (1979-2005, w3/p90)\n")
buf.write("=" * 72 + "\n\n")
buf.write(f"Total river pixels: {len(df):,}\n\n")

# 鈹€鈹€ Panel A & B: Duration 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("鈹€" * 60 + "\n")
buf.write("Panel A/B: Mean Annual CRDHE Duration (weeks yr-1)\n")
buf.write("鈹€" * 60 + "\n")
v_dur = df['mn_dur'].dropna()
buf.write(f"  Global mean:   {v_dur.mean():.4f}\n")
buf.write(f"  Global median: {v_dur.median():.4f}\n")
buf.write(f"  Std:           {v_dur.std():.4f}\n")
buf.write(f"  Range:         [{v_dur.min():.4f}, {v_dur.max():.4f}]\n")
buf.write(f"  % positive:    {100*(v_dur > 0).mean():.1f}%\n")
p10, p90 = v_dur.quantile([0.10, 0.90])
buf.write(f"  P10={p10:.4f}, P25={v_dur.quantile(0.25):.4f}, "
          f"P75={v_dur.quantile(0.75):.4f}, P90={p90:.4f}\n\n")

# Latitudinal extremes
lt_dur = lat_t.dropna(subset=['dur_mean'])
if not lt_dur.empty:
    mx = lt_dur.loc[lt_dur['dur_mean'].idxmax()]
    mn = lt_dur.loc[lt_dur['dur_mean'].idxmin()]
    buf.write(f"  Lat-band peak:   {mx['dur_mean']:.4f} weeks yr-1 @ {mx['lat_center_deg']:.1f} deg\n")
    buf.write(f"  Lat-band trough: {mn['dur_mean']:.4f} weeks yr-1 @ {mn['lat_center_deg']:.1f} deg\n")
    # High-value continuous bands (> global mean)
    high_bands = lt_dur[lt_dur['dur_mean'] > v_dur.mean()]
    if not high_bands.empty:
        buf.write(f"  Lat bands > global mean: {high_bands['lat_center_deg'].min():.0f} deg "
                  f"to {high_bands['lat_center_deg'].max():.0f} deg "
                  f"({len(high_bands)} bands)\n")

# Basin Top-10
BASIN_CSV = os.path.join(R_DIR, "02_Tables", "08_table_basin.csv")
if os.path.exists(BASIN_CSV):
    bs_t_f1 = pd.read_csv(BASIN_CSV)
    bs_t_f1 = bs_t_f1[bs_t_f1['RIVERBASIN'] != 'Outside_basins']
    buf.write("\n  Top 10 basins by mean duration:\n")
    top10_dur = bs_t_f1.nlargest(10, 'mean_dur_mean')
    for i, (_, row) in enumerate(top10_dur.iterrows()):
        buf.write(f"    {i+1:>2}. {str(row['RIVERBASIN'])[:28]:<28s} "
                  f"{row['mean_dur_mean']:.4f} weeks yr-1 "
                  f"({row.get('CONTINENT', 'N/A')})\n")

# 鈹€鈹€ Panel C & D: Frequency 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel C/D: Mean Annual CRDHE Frequency (events yr-1)\n")
buf.write("鈹€" * 60 + "\n")
v_freq = df['mn_freq'].dropna()
buf.write(f"  Global mean:   {v_freq.mean():.4f}\n")
buf.write(f"  Global median: {v_freq.median():.4f}\n")
buf.write(f"  Std:           {v_freq.std():.4f}\n")
buf.write(f"  Range:         [{v_freq.min():.4f}, {v_freq.max():.4f}]\n")
buf.write(f"  % positive:    {100*(v_freq > 0).mean():.1f}%\n")
p10, p90 = v_freq.quantile([0.10, 0.90])
buf.write(f"  P10={p10:.4f}, P25={v_freq.quantile(0.25):.4f}, "
          f"P75={v_freq.quantile(0.75):.4f}, P90={p90:.4f}\n\n")

lt_freq = lat_t.dropna(subset=['freq_mean'])
if not lt_freq.empty:
    mx = lt_freq.loc[lt_freq['freq_mean'].idxmax()]
    mn = lt_freq.loc[lt_freq['freq_mean'].idxmin()]
    buf.write(f"  Lat-band peak:   {mx['freq_mean']:.4f} events yr-1 @ {mx['lat_center_deg']:.1f} deg\n")
    buf.write(f"  Lat-band trough: {mn['freq_mean']:.4f} events yr-1 @ {mn['lat_center_deg']:.1f} deg\n")
    high_bands = lt_freq[lt_freq['freq_mean'] > v_freq.mean()]
    if not high_bands.empty:
        buf.write(f"  Lat bands > global mean: {high_bands['lat_center_deg'].min():.0f} deg "
                  f"to {high_bands['lat_center_deg'].max():.0f} deg "
                  f"({len(high_bands)} bands)\n")

if os.path.exists(BASIN_CSV):
    buf.write("\n  Top 10 basins by mean frequency:\n")
    top10_freq = bs_t_f1.nlargest(10, 'mean_freq_mean')
    for i, (_, row) in enumerate(top10_freq.iterrows()):
        buf.write(f"    {i+1:>2}. {str(row['RIVERBASIN'])[:28]:<28s} "
                  f"{row['mean_freq_mean']:.4f} events yr-1 "
                  f"({row.get('CONTINENT', 'N/A')})\n")

buf.write("\n" + "=" * 72 + "\n")

summary_path = os.path.join(FIG_DIR, 'summary_fig1.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"  Summary -> {summary_path}")
print("DONE")

