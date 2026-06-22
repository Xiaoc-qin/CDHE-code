# -*- coding: utf-8 -*-
"""
fig2_hist_intensity.py
=======================
Paper Figure 2 鈥?Historical CRDHE Intensity (bivariate, 1979鈥?005, w3/p90)

Layout (2脳2 grid):
  (a) Bivariate map (HW 脳 Drought intensity, multiVarMap2 palette #9)
      + square 10脳10 discrete legend inside bottom-left
  (b) Dual X-axis latitude profile (HW & Drought mean lines only)
  (c) Two-row basin bar chart: top=HW (descending), bottom=Drought (same order)
      Colors by continent
  (d) Bivariate scatter (each pixel, colored by multiVarMap2)

Double-column figure (180 mm 鈮?7.08 in).
"""
import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import rankdata
from adjustText import adjust_text

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['mathtext.default'] = 'regular'

# 鈹€鈹€ Font sizes 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FS_PANEL = 12;  FS_LABEL = 8;  FS_TICK = 7;  FS_LEG = 6.5

# 鈹€鈹€ Paths 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BASE = os.environ.get("CRDHE_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
R_DIR    = os.path.join(BASE, "04_Results", "w3_p90")
GRID_CSV = os.path.join(R_DIR, "01_Spatial", "07_river_grid_w3p90.csv")
INTH_CSV = os.path.join(R_DIR, "01_Spatial", "08_spatial_mean_int_H.csv")
INTD_CSV = os.path.join(R_DIR, "01_Spatial", "08_spatial_mean_int_D.csv")
LAT_CSV  = os.path.join(R_DIR, "02_Tables",  "08_table_latitudinal.csv")
BASIN_CSV= os.path.join(R_DIR, "02_Tables",  "08_table_basin.csv")
LAND_SHP = os.path.join(BASE, "01_Data_Raw", "ne_110m_land", "ne_110m_land.shp")
FIG_DIR = os.environ.get("CRDHE_FIGURE_DIR", os.path.join(BASE, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# 鈹€鈹€ Intensity colours (from multiVarMap2 palette #9 corners) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
# HW  = BR corner (high A, low B):  palette[1] = [78,174,209]/255
# Drought = TL corner (low A, high B): palette[2] = [223,78,167]/255
_pal9 = np.array([[233,231,242],[78,174,209],[223,78,167],[37,19,139]]) / 255.
HW_COL  = mpl.colors.to_hex(_pal9[1])   # '#4eaed1'
DRO_COL = mpl.colors.to_hex(_pal9[2])   # '#df4ea7'

# 鈹€鈹€ Load & merge 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
print("Loading data ...")
grid = pd.read_csv(GRID_CSV)
intH = pd.read_csv(INTH_CSV)[['pixel_id', 'mn_intH']]
intD = pd.read_csv(INTD_CSV)[['pixel_id', 'mn_intD']]
lat_t = pd.read_csv(LAT_CSV)
bs_t  = pd.read_csv(BASIN_CSV)

df = grid.merge(intH, on='pixel_id').merge(intD, on='pixel_id')
print(f"  Merged pixels: {len(df):,}")

SIZE_MAP = {'L1': 2.0, 'L2': 0.8, 'L3': 0.25, 'L4': 0.10}
df['sz'] = df['rv_level'].map(SIZE_MAP).fillna(0.03)

# 鈹€鈹€ Robinson projected Y 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_ROB = ccrs.Robinson()
_PC  = ccrs.PlateCarree()

def lat_to_rob_y(lats):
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

# 鈹€鈹€ Basin clean name 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def clean_name(n):
    return re.sub(r'\s*\(.*?\)', '', str(n)).strip() if pd.notna(n) else n

# 鈹€鈹€ Continent colours 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
CONTS = sorted([c for c in df['CONTINENT'].dropna().unique()])
_CM   = plt.cm.get_cmap('tab10', len(CONTS))
CCOL  = {c: _CM(i) for i, c in enumerate(CONTS)}
def ccol(c): return CCOL.get(c, '#888888')

# 鈹€鈹€ multiVarMap2 bivariate coloring 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
BIVAR_PALETTES = {
    9: np.array([[233,231,242],[78,174,209],[223,78,167],[37,19,139]]) / 255.,
}
BIV_PALETTE = 9

def multiVarMap2(A, B, palette_id=9, normalize='quantile'):
    """Continuous bilinear 4-corner colour interpolation."""
    atla = BIVAR_PALETTES[palette_id]
    a = np.asarray(A, float).ravel()
    b = np.asarray(B, float).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    if normalize == 'quantile':
        nA = np.zeros_like(a); nB = np.zeros_like(b)
        nA[mask] = (rankdata(a[mask]) - 1) / max(mask.sum() - 1, 1)
        nB[mask] = (rankdata(b[mask]) - 1) / max(mask.sum() - 1, 1)
    else:
        a_min, a_max = np.nanmin(a[mask]), np.nanmax(a[mask])
        b_min, b_max = np.nanmin(b[mask]), np.nanmax(b[mask])
        nA = np.clip((a - a_min) / (a_max - a_min + 1e-30), 0, 1)
        nB = np.clip((b - b_min) / (b_max - b_min + 1e-30), 0, 1)
    nA = np.clip(nA, 0, 1); nB = np.clip(nB, 0, 1)
    colors = (nA[:,None] *  nB[:,None] * atla[3]
            + nA[:,None] * (1-nB[:,None]) * atla[1]
            + (1-nA[:,None]) *  nB[:,None] * atla[2]
            + (1-nA[:,None]) * (1-nB[:,None]) * atla[0])
    colors[~mask] = [0.85, 0.85, 0.85]
    return np.clip(colors, 0, 1)


def multiVarMap2_legend(ax, palette_id=9, piece_num=10,
                        labelA='', labelB='',
                        a_range=(0,1), b_range=(0,1)):
    """Draw square bivariate legend with discrete 10脳10 grid."""
    n = piece_num
    aa = np.linspace(0, 1, n)
    bb = np.linspace(0, 1, n)
    AA, BB = np.meshgrid(aa, bb)
    atla = BIVAR_PALETTES[palette_id]
    nA = AA.ravel()[:, None]; nB = BB.ravel()[:, None]
    colors = (nA * nB * atla[3] + nA * (1-nB) * atla[1]
            + (1-nA) * nB * atla[2] + (1-nA) * (1-nB) * atla[0])
    img = colors.reshape(n, n, 3)
    ax.imshow(img, origin='lower', aspect='equal',
              extent=[0, 1, 0, 1], interpolation='nearest')
    ntk = 5
    ax.set_xticks(np.linspace(0, 1, ntk))
    ax.set_xticklabels([f'{v:.1f}' for v in
                        np.linspace(a_range[0], a_range[1], ntk)], fontsize=5)
    ax.set_yticks(np.linspace(0, 1, ntk))
    ax.set_yticklabels([f'{v:.0f}' for v in
                        np.linspace(b_range[0], b_range[1], ntk)], fontsize=5)
    ax.set_xlabel(labelA, fontsize=6, labelpad=1)
    ax.set_ylabel(labelB, fontsize=6, labelpad=1)
    ax.tick_params(length=2, width=0.5, labelsize=5, pad=1, direction='out')
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)


# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  HELPERS (reused from fig1)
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


def setup_lat_ax(ax):
    ax.set_ylim(ROB_Y_MIN, ROB_Y_MAX)
    ax.set_yticks(LAT_TICK_Y)
    ax.set_yticklabels(LAT_TICK_LBL, fontsize=FS_TICK)
    minor_lats = np.arange(-50, 81, 10)
    ax.yaxis.set_minor_locator(ticker.FixedLocator(lat_to_rob_y(minor_lats)))
    ax.yaxis.set_tick_params(which='minor', length=2, direction='in',
                             color='gray', width=0.5)
    ax.yaxis.set_tick_params(direction='in', labelsize=FS_TICK)


def add_label(ax, txt, x=-0.05, y=1.06):
    ax.text(x, y, txt, transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))


def attach_lat_profile(fig, ax_map, gap=0.005, width=0.12):
    fig.canvas.draw()
    pos = ax_map.get_position()
    return fig.add_axes([pos.x1 + gap, pos.y0, width, pos.height])


# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  BUILD FIGURE 2
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("Drawing figure 2 ...")

# bivariate colors for every pixel
biv_colors = multiVarMap2(df['mn_intH'].values, df['mn_intD'].values,
                           palette_id=BIV_PALETTE, normalize='quantile')
vmax_H = df['mn_intH'].quantile(0.99)
vmax_D = df['mn_intD'].quantile(0.99)

FIG_W = 7.08
FIG_H = 4.8
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)

# 鈹€鈹€ Layout 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
MAP_LEFT = 0.06;  MAP_W = 0.72;  MAP_H = 0.50
MAP_BOT  = 0.46

ax_a = fig.add_axes([MAP_LEFT, MAP_BOT, MAP_W, MAP_H],
                    projection=ccrs.Robinson())

# 鈹€鈹€ (a) Bivariate map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
draw_land(ax_a)
ax_a.scatter(df['lon'], df['lat'], s=df['sz'], c=biv_colors,
             transform=_PC, linewidths=0, rasterized=True, zorder=4)
add_label(ax_a, 'a', -0.01)

# square bivariate legend inside map 鈥?shifted right/up to avoid gridline labels
ax_leg = ax_a.inset_axes([0.06, 0.13, 0.18, 0.30])
multiVarMap2_legend(ax_leg, palette_id=BIV_PALETTE, piece_num=10,
                    labelA='Heatwave (掳C)', labelB=r'Drought (m$^3$ s$^{-1}$)',
                    a_range=(0, vmax_H), b_range=(0, vmax_D))

# 鈹€鈹€ (b) Dual X-axis lat profile (lines only) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_b = attach_lat_profile(fig, ax_a)

lt_h = lat_t.dropna(subset=['int_H_mean'])
lt_h_y = lat_to_rob_y(lt_h['lat_center_deg'].values)
lt_d = lat_t.dropna(subset=['int_D_mean'])
lt_d_y = lat_to_rob_y(lt_d['lat_center_deg'].values)

xlo_H = df['mn_intH'].quantile(0.02); xhi_H = df['mn_intH'].quantile(0.98)
xlo_D = df['mn_intD'].quantile(0.02); xhi_D = df['mn_intD'].quantile(0.98)

# bottom X: Heatwave 鈥?only 2 ticks, last with unit
ax_b.plot(lt_h['int_H_mean'], lt_h_y, color=HW_COL, lw=1.5)
ax_b.set_xlim(max(0, xlo_H * 0.8), xhi_H * 1.1)
ax_b.set_xlabel('')
ax_b.set_xticks([1, 2])
ax_b.set_xticklabels(['1', '2 掳C'], fontsize=FS_TICK, ha='center')
ax_b.tick_params(axis='x', colors=HW_COL, labelsize=FS_TICK)
ax_b.spines['bottom'].set_color(HW_COL)
ax_b.spines['left'].set_visible(False)
ax_b.spines['top'].set_visible(False)

setup_lat_ax(ax_b)
ax_b.yaxis.tick_right(); ax_b.yaxis.set_label_position('right')
ax_b.set_ylabel('Latitude', fontsize=FS_LABEL)
ax_b.axhline(lat_to_rob_y([0])[0], color='#AAAAAA', lw=0.5, ls='--')

# top X: Drought 鈥?ticks inside, 2 ticks with unit on last
ax_b2 = ax_b.twiny()
ax_b2.plot(lt_d['int_D_mean'], lt_d_y, color=DRO_COL, lw=1.5)
ax_b2.set_xlim(max(0, xlo_D * 0.8), xhi_D * 1.1)
ax_b2.set_xlabel('')
ax_b2.set_xticks([200, 600])
ax_b2.set_xticklabels(['200', r'600 m$^3$ s$^{-1}$'], fontsize=FS_TICK, ha='center')
ax_b2.tick_params(axis='x', colors=DRO_COL, labelsize=FS_TICK,
                  direction='in', pad=-12)
ax_b2.spines['top'].set_color(DRO_COL)
ax_b2.spines[['left', 'right']].set_visible(False)
add_label(ax_b, 'b')

# 鈹€鈹€ (c) Two-row basin bar chart (left side of bottom row) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
# Prepare basin data: ALL basins
bs = bs_t[bs_t['RIVERBASIN'] != 'Outside_basins'].copy()
bs['label'] = bs['RIVERBASIN'].apply(clean_name)

hw_mean  = df.groupby('RIVERBASIN')['mn_intH'].mean()
dro_mean = df.groupby('RIVERBASIN')['mn_intD'].mean()
bs['hw_mean']  = bs['RIVERBASIN'].map(hw_mean)
bs['dro_mean'] = bs['RIVERBASIN'].map(dro_mean)
bs = bs.dropna(subset=['hw_mean', 'dro_mean'])
print(f"  Basins plotted: {len(bs)}")

# Sort each variable independently
bs_hw  = bs.sort_values('hw_mean', ascending=False).reset_index(drop=True)
bs_dro = bs.sort_values('dro_mean', ascending=False).reset_index(drop=True)
bs_hw['cl']  = bs_hw['CONTINENT'].apply(ccol)
bs_dro['cl'] = bs_dro['CONTINENT'].apply(ccol)

# bars layout
BAR_LEFT = 0.08;  BAR_W = 0.54
BAR_H1 = 0.16;  BAR_H2 = 0.16;  BAR_GAP = 0.02
BAR_BOT2 = 0.05
BAR_BOT1 = BAR_BOT2 + BAR_H2 + BAR_GAP

ax_c1 = fig.add_axes([BAR_LEFT, BAR_BOT1, BAR_W, BAR_H1])
ax_c2 = fig.add_axes([BAR_LEFT, BAR_BOT2, BAR_W, BAR_H2])

N_bs = len(bs_hw)
xs = np.arange(N_bs)

# Short continent labels for pie
_CONT_SHORT = {
    'Africa': 'Africa', 'Asia': 'Asia', 'Europe': 'Europe',
    'North America, Central America and the Caribbean': 'N.America',
    'South America': 'S.America',
    'South-West Pacific': 'SW.Pacific',
}
def cont_short(c): return _CONT_SHORT.get(c, c)

# helper: add pie chart (interleaved slice order to avoid label overlap)
def add_pie(ax_parent, bs_sorted, pos=[0.55, 0.14, 0.45, 0.88],
            start=90):
    top100 = bs_sorted.head(100)
    cc = top100['CONTINENT'].value_counts().sort_values(ascending=False)
    # interleave: largest, smallest, 2nd-largest, 2nd-smallest, ...
    idx = list(cc.index)
    interleaved = []
    lo, hi = 0, len(idx) - 1
    while lo <= hi:
        interleaved.append(idx[lo]); lo += 1
        if lo <= hi:
            interleaved.append(idx[hi]); hi -= 1
    cc = cc.reindex(interleaved)
    colors = [ccol(c) for c in cc.index]
    labels = [f'{cont_short(c)} ({n})' for c, n in zip(cc.index, cc.values)]
    ax_p = ax_parent.inset_axes(pos)
    wedges, texts = ax_p.pie(
        cc.values, labels=labels, colors=colors,
        startangle=start, labeldistance=1.15,
        textprops={'fontsize': FS_TICK - 1})
    ax_p.text(0, 0, 'Top 100\nbasins', ha='center', va='center',
              fontsize=6.5)
    return ax_p

# 鈹€鈹€ top bar: Heatwave intensity (sorted descending) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_c1.bar(xs, bs_hw['hw_mean'].values, width=1.0,
          color=bs_hw['cl'].values, edgecolor='none')
ax_c1.set_ylabel('')  # no ylabel
ax_c1.tick_params(axis='y', labelsize=FS_TICK)
ax_c1.set_xlim(-0.5, N_bs - 0.5)
ax_c1.set_xticks([])          # no X labels on top bar
ax_c1.spines[['top', 'right']].set_visible(False)
# inside text label instead of ylabel
hw_ymax = bs_hw['hw_mean'].max()
ax_c1.text(10, hw_ymax * 0.85, 'Heatwave (掳C)', fontsize=FS_LABEL,
           color=HW_COL, ha='left', va='top')
# mean line + annotation at x=201
hw_avg = bs_hw['hw_mean'].mean()
ax_c1.axhline(hw_avg, color=HW_COL, lw=0.8, ls='--')
ax_c1.text(176, hw_avg+hw_ymax*0.02, f'basin avg. = {hw_avg:.2f}',
           fontsize=FS_TICK, color=HW_COL, va='bottom', ha='center')
add_label(ax_c1, 'c')
add_pie(ax_c1, bs_hw)

# 鈹€鈹€ bottom bar: Drought intensity (sorted descending independently) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_c2.bar(xs, bs_dro['dro_mean'].values, width=1.0,
          color=bs_dro['cl'].values, edgecolor='none')
ax_c2.set_ylabel('')  # no ylabel
ax_c2.tick_params(axis='y', labelsize=FS_TICK)
ax_c2.set_xlim(-0.5, N_bs - 0.5)
_xt2 = np.arange(0, N_bs, 50)
ax_c2.set_xticks(_xt2)
ax_c2.set_xticklabels([str(i+1) for i in _xt2], fontsize=FS_TICK)
ax_c2.set_xlabel('Basin rank', fontsize=FS_LABEL)
ax_c2.spines[['top', 'right']].set_visible(False)
# inside text label instead of ylabel
dro_ymax = bs_dro['dro_mean'].max()
ax_c2.text(10, dro_ymax * 0.85, r'Drought (m$^3$ s$^{-1}$)', fontsize=FS_LABEL,
           color=DRO_COL, ha='left', va='top')
# mean line + annotation at x=201
dro_avg = bs_dro['dro_mean'].mean()
ax_c2.axhline(dro_avg, color=DRO_COL, lw=0.8, ls='--')
ax_c2.text(176, dro_avg+dro_ymax*0.02, f'basin avg. = {dro_avg:.1f}',
           fontsize=FS_TICK, color=DRO_COL, va='bottom', ha='center')
add_pie(ax_c2, bs_dro)

# 鈹€鈹€ (d) Bivariate scatter 鈥?basin-level values, no legend 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
SCAT_LEFT = BAR_LEFT + BAR_W + 0.08
SCAT_W    = 0.88 - BAR_W - 0.08
SCAT_H    = BAR_H1 + BAR_GAP + BAR_H2
SCAT_BOT  = BAR_BOT2

ax_d = fig.add_axes([SCAT_LEFT, SCAT_BOT, SCAT_W, SCAT_H])

# basin-level means, colored by continent
bs_scat = bs.copy()
bs_scat['cl'] = bs_scat['CONTINENT'].apply(ccol)

ax_d.scatter(bs_scat['hw_mean'], bs_scat['dro_mean'],
             c=bs_scat['cl'].values,
             s=8, alpha=0.8, linewidths=0.3, edgecolors='white')
ax_d.set_xlabel('Heatwave intensity (掳C)', fontsize=FS_LABEL)
ax_d.set_ylabel(r'Drought intensity (m$^3$ s$^{-1}$)', fontsize=FS_LABEL)
ax_d.tick_params(labelsize=FS_TICK)
ax_d.spines[['top', 'right']].set_visible(False)
ax_d.set_xlim(0, bs_scat['hw_mean'].max() * 1.05)
ax_d.set_ylim(0, bs_scat['dro_mean'].max() * 1.05)
add_label(ax_d, 'd', x=-0.10, y=1.06)

# annotate top-5 outliers per variable (union 鈫?deduplicated)
import textalloc as ta
top_hw  = bs_scat.nlargest(5, 'hw_mean')
top_dro = bs_scat.nlargest(5, 'dro_mean')
outliers = pd.concat([top_hw, top_dro]).drop_duplicates(subset='RIVERBASIN')
ol_x = outliers['hw_mean'].values
ol_y = outliers['dro_mean'].values
ol_labels = [clean_name(r) for r in outliers['RIVERBASIN'].values]

ta.allocate(ax_d, ol_x, ol_y, ol_labels,
            x_scatter=bs_scat['hw_mean'].values,
            y_scatter=bs_scat['dro_mean'].values,
            textsize=FS_TICK - 1,
            linecolor='#888888', linewidth=0.5,
            draw_lines=True, min_distance=0.03,
            margin=0.02)

# 鈹€鈹€ Save 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
out = os.path.join(FIG_DIR, 'fig2_hist_intensity')
plt.savefig(out + '.png', dpi=300, bbox_inches='tight')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.close(fig)
print(f"  -> {out}.png / .pdf")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  SUMMARY 鈫?summary_fig2.txt
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
import io
buf = io.StringIO()

buf.write("=" * 72 + "\n")
buf.write(" Figure 2 - Historical CRDHE Intensity (1979-2005, w3/p90)\n")
buf.write("=" * 72 + "\n\n")
buf.write(f"Total river pixels: {len(df):,}\n")
buf.write(f"Basins plotted: {len(bs)}\n\n")

# 鈹€鈹€ Panel A: Bivariate Map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("鈹€" * 60 + "\n")
buf.write("Panel A: Bivariate Map 鈥?HW 脳 Drought Intensity\n")
buf.write("鈹€" * 60 + "\n")
for label, col, unit in [("Heatwave intensity", "mn_intH", "degC"),
                          ("Drought intensity",  "mn_intD", "m3 s-1")]:
    v = df[col].dropna()
    buf.write(f"\n  {label} ({unit}):\n")
    buf.write(f"    Global mean:   {v.mean():.4f}\n")
    buf.write(f"    Global median: {v.median():.4f}\n")
    buf.write(f"    Std:           {v.std():.4f}\n")
    buf.write(f"    Range:         [{v.min():.4f}, {v.max():.4f}]\n")
    p10, p25, p75, p90 = v.quantile([0.10, 0.25, 0.75, 0.90])
    buf.write(f"    P10={p10:.4f}, P25={p25:.4f}, P75={p75:.4f}, P90={p90:.4f}\n")
    buf.write(f"    % positive:    {100*(v > 0).mean():.1f}%\n")

# Bivariate correlation
from scipy.stats import pearsonr, spearmanr
mask = np.isfinite(df['mn_intH'].values) & np.isfinite(df['mn_intD'].values)
if mask.sum() > 10:
    r_p, p_p = pearsonr(df.loc[mask, 'mn_intH'], df.loc[mask, 'mn_intD'])
    r_s, p_s = spearmanr(df.loc[mask, 'mn_intH'], df.loc[mask, 'mn_intD'])
    buf.write(f"\n  Bivariate correlation (HW vs Drought):\n")
    buf.write(f"    Pearson r  = {r_p:.4f}  (p = {p_p:.2e})\n")
    buf.write(f"    Spearman 蟻 = {r_s:.4f}  (p = {p_s:.2e})\n")

# 鈹€鈹€ Panel B: Latitudinal Profile 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel B: Latitudinal Profile\n")
buf.write("鈹€" * 60 + "\n")
for label, col, unit in [("HW intensity", "int_H_mean", "degC"),
                          ("Drought intensity", "int_D_mean", "m3 s-1")]:
    lt_sub = lat_t.dropna(subset=[col])
    if lt_sub.empty:
        continue
    mx = lt_sub.loc[lt_sub[col].idxmax()]
    mn = lt_sub.loc[lt_sub[col].idxmin()]
    buf.write(f"\n  {label} ({unit}):\n")
    buf.write(f"    Lat-band peak:   {mx[col]:.4f} @ {mx['lat_center_deg']:.1f} deg\n")
    buf.write(f"    Lat-band trough: {mn[col]:.4f} @ {mn['lat_center_deg']:.1f} deg\n")

# 鈹€鈹€ Panel C: Basin Bar Chart 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel C: Basin Ranking\n")
buf.write("鈹€" * 60 + "\n")
buf.write(f"  Basin-average HW intensity:  mean={bs_hw['hw_mean'].mean():.4f} degC\n")
buf.write(f"  Basin-average Dro intensity: mean={bs_dro['dro_mean'].mean():.1f} m3 s-1\n")

buf.write("\n  Top 10 basins (Heatwave intensity):\n")
for i, (_, row) in enumerate(bs_hw.head(10).iterrows()):
    buf.write(f"    {i+1:>2}. {clean_name(row['RIVERBASIN'])[:28]:<28s} "
              f"{row['hw_mean']:.4f} degC  ({row.get('CONTINENT', 'N/A')})\n")
buf.write("\n  Top 10 basins (Drought intensity):\n")
for i, (_, row) in enumerate(bs_dro.head(10).iterrows()):
    buf.write(f"    {i+1:>2}. {clean_name(row['RIVERBASIN'])[:28]:<28s} "
              f"{row['dro_mean']:.1f} m3 s-1 ({row.get('CONTINENT', 'N/A')})\n")

# Continent distribution of top 100
buf.write("\n  Top 100 basins 鈥?Continent distribution (HW):\n")
top100_hw = bs_hw.head(100)
cc_hw = top100_hw['CONTINENT'].value_counts()
for c, n in cc_hw.items():
    buf.write(f"    {c}: {n} basins ({n}%)\n")

buf.write("\n  Top 100 basins 鈥?Continent distribution (Drought):\n")
top100_dro = bs_dro.head(100)
cc_dro = top100_dro['CONTINENT'].value_counts()
for c, n in cc_dro.items():
    buf.write(f"    {c}: {n} basins ({n}%)\n")

# 鈹€鈹€ Panel D: Scatter 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panel D: Basin-level Bivariate Scatter\n")
buf.write("鈹€" * 60 + "\n")
buf.write(f"  Basins plotted: {len(bs_scat)}\n")
if len(bs_scat) > 5:
    r_bs, _ = pearsonr(bs_scat['hw_mean'], bs_scat['dro_mean'])
    buf.write(f"  Pearson r (basin-level): {r_bs:.4f}\n")
buf.write("\n  Top 5 outliers (HW or Drought):\n")
for _, row in outliers.iterrows():
    buf.write(f"    {clean_name(row['RIVERBASIN'])[:28]:<28s}  "
              f"HW={row['hw_mean']:.4f} degC  Dro={row['dro_mean']:.1f} m3 s-1\n")

buf.write("\n" + "=" * 72 + "\n")

summary_path = os.path.join(FIG_DIR, 'summary_fig2.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"  Summary -> {summary_path}")
print("DONE")

