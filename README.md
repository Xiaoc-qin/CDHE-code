# Figure code for compound river drought-heatwave analysis

This repository contains the Python scripts used to generate Figs. 1-5 for the manuscript on global compound river drought-heatwave events.

## Contents

- `scripts/fig1_hist_dur_freq.py`: historical CDHE duration and frequency.
- `scripts/fig2_hist_intensity.py`: historical heatwave- and drought-component intensities.
- `scripts/fig3_future_projections.py`: future CDHE projections and persistence thresholds.
- `scripts/fig4_asymmetric_coupling.py`: directional conditional co-occurrence.
- `scripts/fig5_copula_rp.py`: copula-based return-period contraction.

## Data inputs

The scripts use processed analysis outputs generated from FutureStreams discharge and river water-temperature simulations, Earth2Observe reference data, river-grid metadata, and derived CDHE metrics. The processed input files are not included in this code-only repository.

Expected directory layout under `CRDHE_PROJECT_ROOT`:

```text
CRDHE_PROJECT_ROOT/
  01_Data_Raw/
    ne_110m_land/
  02_Data_Interim/
    w3_p90/
      05_annual_metrics/
  04_Results/
    w3_p90/
      01_Spatial/
      02_Tables/
```

## Running the scripts

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the project root and output directory, then run the scripts:

```bash
export CRDHE_PROJECT_ROOT=/path/to/project/root
export CRDHE_FIGURE_DIR=/path/to/output/figures
python scripts/fig1_hist_dur_freq.py
python scripts/fig2_hist_intensity.py
python scripts/fig3_future_projections.py
python scripts/fig4_asymmetric_coupling.py
python scripts/fig5_copula_rp.py
```

On Windows PowerShell:

```powershell
$env:CRDHE_PROJECT_ROOT = "E:\futurestreams"
$env:CRDHE_FIGURE_DIR = "E:\futurestreams\03_Scripts\CRDHE_260330\figures"
python scripts\fig1_hist_dur_freq.py
```

Each script writes a figure file and a text summary to `CRDHE_FIGURE_DIR`.

## Notes

These scripts reproduce the final figure rendering from processed analysis products. Raw third-party datasets should be obtained from their original providers as described in the manuscript Data availability statement.
