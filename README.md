# How much do common pipeline mistakes inflate CSF proteomic biomarker performance for Alzheimer's disease?

**A reproduction and extension of Bader et al. (2020).**

> Status: in progress. Results will be added as each step is completed.

## Question

Biomarker studies often have few patients and many candidate proteins, so small
pipeline mistakes can make a classifier look better than it is. This project builds a
**naive** and a **rigorous** pipeline on the same data, then adds the mistakes back one
at a time to measure how much each one inflates the AUC.

## Data

Cerebrospinal fluid (CSF) mass-spectrometry proteomics from Bader et al. (2020), PRIDE
accession [PXD016278](https://www.ebi.ac.uk/pride/archive/projects/PXD016278).
Task: classify Alzheimer's disease vs control from protein levels.

The set has 197 people (88 AD, 109 control) and 1,542 proteins. The AD label is
biochemical: it is defined by CSF tau and amyloid levels, not by symptoms.

Data files are not stored in this repository. To download and prepare them, run
`python src/load_data.py`. Sources and checksums are in `data/sources.json`.

## Methods

_To be completed._

## Results

_To be completed._

## Limitations

_To be completed._

## Setup

Requires Python 3.12. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` records every
installed package, for an exact rebuild on Windows.

## Repository layout

| Folder | Contents |
|---|---|
| `data/` | Raw and processed data (not committed) |
| `src/` | Pipeline code |
| `notebooks/` | Exploration |
| `figures/` | Saved plots |
| `app/` | Streamlit app |
| `docs/` | Write-up and interview notes |

## Citations

- Bader JM, et al. (2020). Proteome profiling in cerebrospinal fluid reveals novel
  biomarkers of Alzheimer's disease. *Molecular Systems Biology* 16: e9356.
  [doi:10.15252/msb.20199356](https://doi.org/10.15252/msb.20199356)
- van Zalm PW, Ahmed S, Fatou B, et al. (2023). Meta-analysis of published cerebrospinal fluid
  proteomics data identifies and validates metabolic enzyme panel as Alzheimer's disease biomarkers.
  *Cell Reports Medicine* 4, 101005. https://doi.org/10.1016/j.xcrm.2023.101005
