# -*- coding: utf-8 -*-
"""
fig4_asymmetric_coupling.py
============================
Paper Figure 4 鈥?Asymmetric Coupling: 螖P(H|D) & 螖P(D|H)

Layout (2 rows 脳 2 columns):
  Row 1: (a) 螖P(H|D) map           (c) P(H|D) dumbbell (top 20 basins)
  Row 2: (b) 螖P(D|H) map           (d) P(D|H) dumbbell (top 20 basins)
  Shared diverging colorbar below maps A & B
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import TwoSlopeNorm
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
CSV_PATH = os.path.join(R_DIR, "01_Spatial",
                        "test_asymmetric_coupling_rcp8p5_2050_2079.csv")
LAND_SHP = os.path.join(BASE, "01_Data_Raw", "ne_110m_land", "ne_110m_land.shp")
FIG_DIR = os.environ.get("CRDHE_FIGURE_DIR", os.path.join(BASE, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

SIZE_MAP = {'L1': 2.0, 'L2': 0.8, 'L3': 0.25, 'L4': 0.10}

# 鈹€鈹€ Projections 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_PC  = ccrs.PlateCarree()
_ROB = ccrs.Robinson()

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  DATA
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("Loading data ...")
df = pd.read_csv(CSV_PATH)
df['sz'] = df['rv_level'].map(SIZE_MAP).fillna(0.03) * 2/3

lon = df['lon'].values
lat = df['lat'].values
sz  = df['sz'].values

# Delta arrays
delta_phd = df['delta_p_h_given_d'].values   # 螖P(H|D)
delta_pdh = df['delta_p_d_given_h'].values   # 螖P(D|H)

print(f"  Pixels: {len(df):,}")
print(f"  螖P(H|D): mean={np.nanmean(delta_phd):+.4f}")
print(f"  螖P(D|H): mean={np.nanmean(delta_pdh):+.4f}")

# 鈹€鈹€ Basin aggregation for dumbbell 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
basin_agg = df.groupby('RIVERBASIN').agg(
    hist_phd=('p_h_given_d_hist', 'mean'),
    fut_phd =('p_h_given_d_fut',  'mean'),
    delta_phd=('delta_p_h_given_d','mean'),
    hist_pdh=('p_d_given_h_hist', 'mean'),
    fut_pdh =('p_d_given_h_fut',  'mean'),
    delta_pdh=('delta_p_d_given_h','mean'),
    CONTINENT=('CONTINENT', 'first'),
    n=('pixel_id', 'count'),
).reset_index()

# Filter basins with enough pixels
MIN_PIX = 50
basin_agg = basin_agg[basin_agg['n'] >= MIN_PIX]

# Continent colors (same as fig2: tab10 by sorted unique continent)
CONTS = sorted(basin_agg['CONTINENT'].dropna().unique())
_CM   = plt.cm.get_cmap('tab10', len(CONTS))
CCOL  = {c: _CM(i) for i, c in enumerate(CONTS)}
def ccol(c): return CCOL.get(c, '#888888')

# Top 50 by 螖P(H|D)
top_phd = basin_agg.nlargest(50, 'delta_phd').sort_values('delta_phd')
# Top 50 by 螖P(D|H)
top_pdh = basin_agg.nlargest(50, 'delta_pdh').sort_values('delta_pdh')

print(f"  Top 50 basins (螖P(H|D)): max 螖 = {top_phd['delta_phd'].max():.4f}")
print(f"  Top 50 basins (螖P(D|H)): max 螖 = {top_pdh['delta_pdh'].max():.4f}")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  DRAW
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
print("\nDrawing figure 4 ...")

HIST_COL = '#1f77b4'   # blue
FUT_COL  = '#d62728'   # red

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


# 鈹€鈹€ Continent short names (same as fig2) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
_CONT_SHORT = {
    'Africa': 'Africa', 'Asia': 'Asia', 'Europe': 'Europe',
    'North America, Central America and the Caribbean': 'N.America',
    'South America': 'S.America',
    'South-West Pacific': 'SW.Pacific',
}
def cont_short(c): return _CONT_SHORT.get(c, c)

# 鈹€鈹€ Dumbbell helper (vertical: basins on X, probability on Y) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def draw_dumbbell_v(ax, basin_df, hist_col, fut_col, title, sort_col):
    """Vertical dumbbell: X=basins (sorted by hist desc), Y=probability 0-1."""
    bdf = basin_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    n = len(bdf)
    hist_vals = bdf[hist_col].values
    fut_vals  = bdf[fut_col].values
    conts     = bdf['CONTINENT'].values

    x_pos = np.arange(n)

    for i in range(n):
        ax.plot([x_pos[i], x_pos[i]], [hist_vals[i], fut_vals[i]],
                color='#AAAAAA', lw=0.4, zorder=2)

    ax.scatter(x_pos, hist_vals, s=3, c=HIST_COL, alpha=0.5, zorder=5,
               label='Historical (1979鈥?005)')
    ax.scatter(x_pos, fut_vals,  s=3, c=FUT_COL,  alpha=0.5, zorder=5,
               label='Future (2050鈥?079) under RCP8.5')

    ax.set_xticks([])
    ax.set_xlim(-1, n)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.spines[['top', 'right', 'bottom']].set_visible(False)
    ax.set_title(title, fontsize=FS_LABEL, pad=3)
    ax.grid(axis='y', color='#EEEEEE', lw=0.5, zorder=0)

    # Continent heatmap strip (below X axis, no gaps)
    bbox = ax.get_position()
    strip_h = 0.008
    ax_strip = ax.figure.add_axes([bbox.x0, bbox.y0 - strip_h - 0.001,
                                    bbox.width, strip_h])
    for i in range(n):
        ax_strip.bar(x_pos[i], 1, width=1.0, color=ccol(conts[i]),
                     edgecolor='none')
    ax_strip.set_xlim(-0.5, n - 0.5)
    ax_strip.set_ylim(0, 1)
    ax_strip.axis('off')

    return ax


# 鈹€鈹€ Figure setup 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
FIG_W = 7.08
FIG_H = 5.8
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)

# Layout: 3 rows, tight
MAP_W   = 0.47
MAP_H   = 0.36       # tall to push Robinson globe larger
MAP_GAP = 0.01
MAP_L1  = 0.01
MAP_L2  = MAP_L1 + MAP_W + MAP_GAP

DB_H    = 0.22

R1_B    = 0.62        # maps 鈥?push high
R2_B    = 0.33        # c dumbbell
R3_B    = 0.05        # d dumbbell
LEG_B   = -0.01       # continent legend (below figure, bbox_inches='tight' clips)

PANEL_X = 0.005

# Shared diverging colormap
cmap_div = plt.get_cmap('RdBu_r')
ext = max(np.nanpercentile(np.abs(delta_phd), 99),
          np.nanpercentile(np.abs(delta_pdh), 99), 0.01)
norm_div = TwoSlopeNorm(vcenter=0, vmin=-ext, vmax=ext)

# 鈹€鈹€ Panel A: 螖P(Drought|Heatwave) map  [LEFT] 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_a = fig.add_axes([MAP_L1, R1_B, MAP_W, MAP_H], projection=_ROB)
draw_land(ax_a)
sc_a = ax_a.scatter(lon, lat, s=sz, c=delta_pdh, cmap=cmap_div, norm=norm_div,
                    transform=_PC, linewidths=0, rasterized=True, zorder=4)
ax_a.set_title('螖P(Drought | Heatwave)', fontsize=FS_LABEL, pad=2)
fig.text(PANEL_X, R1_B + MAP_H - 0.015, 'a', fontsize=FS_PANEL,
         fontweight='bold', va='top', ha='left')

# 鈹€鈹€ Panel B: 螖P(Heatwave|Drought) map  [RIGHT] 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_b = fig.add_axes([MAP_L2, R1_B, MAP_W, MAP_H], projection=_ROB)
draw_land(ax_b)
sc_b = ax_b.scatter(lon, lat, s=sz, c=delta_phd, cmap=cmap_div, norm=norm_div,
                    transform=_PC, linewidths=0, rasterized=True, zorder=4)
ax_b.set_title('螖P(Heatwave | Drought)', fontsize=FS_LABEL, pad=2)
fig.text(MAP_L2, R1_B + MAP_H - 0.015, 'b', fontsize=FS_PANEL,
         fontweight='bold', va='top', ha='left')

# 鈹€鈹€ Resolve map bboxes for colorbar and dumbbell alignment 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
fig.canvas.draw()
bb_a = ax_a.get_position()
bb_b = ax_b.get_position()

# 鈹€鈹€ Shared colorbar (tight below maps) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
CB_B = bb_a.y0 - 0.02     # just below the actual globe bottom
cb_left  = bb_a.x0 + 0.05
cb_right = bb_b.x1 - 0.05
cb_ax = fig.add_axes([cb_left, CB_B, cb_right - cb_left, 0.010])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_div, cmap=cmap_div),
                  cax=cb_ax, orientation='horizontal')
cb.set_label('螖Probability (Future 鈭?Historical)', fontsize=FS_TICK)
cb.ax.tick_params(labelsize=FS_TICK - 1)

DB_L  = bb_a.x0
DB_R  = bb_b.x1
DB_W_ = DB_R - DB_L

# 鈹€鈹€ Panel C: P(Drought|Heatwave) dumbbell 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_c = fig.add_axes([DB_L, R2_B, DB_W_, DB_H])
draw_dumbbell_v(ax_c, basin_agg, 'hist_pdh', 'fut_pdh',
                'P(Drought | Heatwave)', 'hist_pdh')
ax_c.legend(fontsize=FS_LEG, loc='upper right', frameon=True,
            framealpha=0.8, edgecolor='none')
fig.text(PANEL_X, R2_B + DB_H + 0.015, 'c', fontsize=FS_PANEL,
         fontweight='bold', va='bottom', ha='left')

# 鈹€鈹€ Panel D: P(Heatwave|Drought) dumbbell 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
ax_d = fig.add_axes([DB_L, R3_B, DB_W_, DB_H])
draw_dumbbell_v(ax_d, basin_agg, 'hist_phd', 'fut_phd',
                'P(Heatwave | Drought)', 'hist_phd')
fig.text(PANEL_X, R3_B + DB_H + 0.015, 'd', fontsize=FS_PANEL,
         fontweight='bold', va='bottom', ha='left')

# 鈹€鈹€ Continent legend (horizontal, bottom of figure) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
from matplotlib.patches import Patch
cont_handles = [Patch(facecolor=ccol(c), label=cont_short(c))
                for c in CONTS]
fig.legend(handles=cont_handles, fontsize=FS_LEG, loc='lower center',
           ncol=len(CONTS), frameon=False,
           bbox_to_anchor=(0.5, LEG_B))

# 鈹€鈹€ Save 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
out = os.path.join(FIG_DIR, 'fig4_asymmetric_coupling')
plt.savefig(out + '.png', dpi=300, bbox_inches='tight')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.close(fig)
print(f"\n鉁?Saved: {out}.png / .pdf")

# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
#  SUMMARY 鈫?summary_fig4.txt
# 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
import io
buf = io.StringIO()

buf.write("=" * 72 + "\n")
buf.write(" Figure 4 - Asymmetric Coupling: Delta P(H|D) & Delta P(D|H)\n")
buf.write(f" (RCP8.5, 2050-2079 vs 1979-2005)\n")
buf.write("=" * 72 + "\n\n")
buf.write(f"Total river pixels: {len(df):,}\n")
buf.write(f"Basins (>={MIN_PIX} pixels): {len(basin_agg)}\n\n")

# 鈹€鈹€ Panel A: 螖P(H|D) Map 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("鈹€" * 60 + "\n")
buf.write("Panel A: 螖P(H|D) 鈥?Change in P(Heatwave | Drought)\n")
buf.write("鈹€" * 60 + "\n")
for label, d_arr, h_arr, f_arr in [
    ('P(H|D)', delta_phd, df['p_h_given_d_hist'].values, df['p_h_given_d_fut'].values),
    ('P(D|H)', delta_pdh, df['p_d_given_h_hist'].values, df['p_d_given_h_fut'].values),
]:
    fin_h = h_arr[np.isfinite(h_arr)]
    fin_f = f_arr[np.isfinite(f_arr)]
    fin_d = d_arr[np.isfinite(d_arr)]
    buf.write(f"\n  {label}:\n")
    buf.write(f"    Historical: mean={np.mean(fin_h):.4f}, median={np.median(fin_h):.4f}, "
              f"[P10={np.percentile(fin_h,10):.4f}, P90={np.percentile(fin_h,90):.4f}]\n")
    buf.write(f"    Future:     mean={np.mean(fin_f):.4f}, median={np.median(fin_f):.4f}, "
              f"[P10={np.percentile(fin_f,10):.4f}, P90={np.percentile(fin_f,90):.4f}]\n")
    buf.write(f"    Delta:      mean={np.mean(fin_d):+.4f}, median={np.median(fin_d):+.4f}\n")
    buf.write(f"    % increase (螖>0): {100*(fin_d > 0).mean():.1f}%\n")
    buf.write(f"    % decrease (螖<0): {100*(fin_d < 0).mean():.1f}%\n")

# Asymmetry test
buf.write("\n  Asymmetry test (P(H|D) > P(D|H)):\n")
h_phd_arr = df['p_h_given_d_hist'].values
h_pdh_arr = df['p_d_given_h_hist'].values
f_phd_arr = df['p_h_given_d_fut'].values
f_pdh_arr = df['p_d_given_h_fut'].values
asym_h = np.nanmean(h_phd_arr > h_pdh_arr) * 100
asym_f = np.nanmean(f_phd_arr > f_pdh_arr) * 100
buf.write(f"    Historical: {asym_h:.1f}% pixels P(H|D) > P(D|H)\n")
buf.write(f"    Future:     {asym_f:.1f}% pixels P(H|D) > P(D|H)\n")
buf.write(f"    Shift:      {asym_f - asym_h:+.1f} pp\n")

# Continent breakdown
buf.write("\n  Continent breakdown (mean 螖P):\n")
cont_delta = df.groupby('CONTINENT').agg(
    delta_phd_mean=('delta_p_h_given_d', 'mean'),
    delta_pdh_mean=('delta_p_d_given_h', 'mean'),
    n=('pixel_id', 'count'),
    pct_phd_inc=('delta_p_h_given_d', lambda x: 100*(x > 0).mean()),
    pct_pdh_inc=('delta_p_d_given_h', lambda x: 100*(x > 0).mean()),
).sort_values('delta_phd_mean', ascending=False)
buf.write(f"  {'Continent':<40s} {'n':>6s} {'dP(H|D)':>10s} {'%inc':>6s} {'dP(D|H)':>10s} {'%inc':>6s}\n")
for cont, row in cont_delta.iterrows():
    buf.write(f"  {str(cont)[:40]:<40s} {row['n']:>6.0f} "
              f"{row['delta_phd_mean']:>+10.4f} {row['pct_phd_inc']:>5.1f}% "
              f"{row['delta_pdh_mean']:>+10.4f} {row['pct_pdh_inc']:>5.1f}%\n")

# 鈹€鈹€ Panels C & D: Dumbbell Charts 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
buf.write("\n" + "鈹€" * 60 + "\n")
buf.write("Panels C & D: Top Basins Dumbbell Charts\n")
buf.write("鈹€" * 60 + "\n")

buf.write("\n  Top 10 basins by 螖P(H|D):\n")
for _, row in top_phd.tail(10).iloc[::-1].iterrows():
    buf.write(f"    {str(row['RIVERBASIN'])[:28]:<28s}  "
              f"hist={row['hist_phd']:.4f} 鈫?fut={row['fut_phd']:.4f}  "
              f"螖={row['delta_phd']:+.4f}  ({row['CONTINENT']})\n")

buf.write("\n  Top 10 basins by 螖P(D|H):\n")
for _, row in top_pdh.tail(10).iloc[::-1].iterrows():
    buf.write(f"    {str(row['RIVERBASIN'])[:28]:<28s}  "
              f"hist={row['hist_pdh']:.4f} 鈫?fut={row['fut_pdh']:.4f}  "
              f"螖={row['delta_pdh']:+.4f}  ({row['CONTINENT']})\n")

# Basin-level summary stats
buf.write(f"\n  Basin-level summary (all basins >={MIN_PIX} pixels):\n")
buf.write(f"    螖P(H|D): mean={basin_agg['delta_phd'].mean():+.4f}, "
          f"median={basin_agg['delta_phd'].median():+.4f}, "
          f"%>0={100*(basin_agg['delta_phd']>0).mean():.1f}%\n")
buf.write(f"    螖P(D|H): mean={basin_agg['delta_pdh'].mean():+.4f}, "
          f"median={basin_agg['delta_pdh'].median():+.4f}, "
          f"%>0={100*(basin_agg['delta_pdh']>0).mean():.1f}%\n")

buf.write("\n" + "=" * 72 + "\n")

summary_path = os.path.join(FIG_DIR, 'summary_fig4.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"  Summary -> {summary_path}")
print("DONE")


