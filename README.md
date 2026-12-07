# How much do common pipeline mistakes inflate CSF proteomic biomarker performance for Alzheimer's disease?

**A reproduction and extension of Bader et al. (2020), using public data.**

## The answer

**AUC fell from 0.92 to 0.85 once five common mistakes were removed**, an inflation of 0.07
(95% CI 0.02 to 0.12). Put another way, the share of patient–control pairs ranked the wrong way
round is 15%, not 8%.

![Change in AUC from each mistake](figures/05_inflation.png)

- **The mistakes compound.** Their separate effects sum to about 0.03, but together they add 0.07.
- **The signal is real.** 0.85 at hospitals the model never saw is far better than age and sex alone (0.60).
- **It is not ready for patients.** Predicted probabilities were wrong at new hospitals.

[Two-page write-up (PDF)](docs/writeup.pdf) · [Run the app](#run-the-app) · [How to run everything](docs/how_to_run.md)

## Question

Biomarker studies often have few patients and many candidate proteins, so small pipeline mistakes
can make a classifier look better than it is. This project builds a **naive** and a **rigorous**
pipeline on the same data, then adds each mistake back to measure its effect on the AUC.

## Data

Mass-spectrometry proteomics of cerebrospinal fluid (CSF, the fluid around the brain and spine)
from Bader et al. (2020), PRIDE accession
[PXD016278](https://www.ebi.ac.uk/pride/archive/projects/PXD016278): 197 people and 1,542 proteins.

| Site | People | AD | Control | Used in rigorous pipeline |
|---|---|---|---|---|
| Sweden | 60 | 29 | 31 | Yes |
| Magdeburg | 38 | 26 | 12 | Yes |
| Berlin | 83 | 33 | 50 | Yes |
| Kiel | 16 | 0 | 16 | No: all controls, median age 32 |

The AD label is biochemical: it is defined by CSF tau and amyloid levels, not by symptoms. Tau is
therefore excluded from the rigorous models, because it would help predict itself.

## Methods

| | Naive pipeline | Rigorous pipeline |
|---|---|---|
| Test people | Random cross-validation folds | A hospital never used in training |
| Choosing the top 20 proteins | Using everyone | Training hospitals only |
| Cleaning and scaling | Using everyone | Training hospitals only |
| Tau (part of the label) | Kept | Removed |
| Kiel (young controls) | Kept | Removed |

The comparison uses the same model on both sides: logistic regression on the top 20 proteins. The
headline measure, fixed in advance, is the mean AUC over the three held-out hospitals. Confidence
intervals resample the test people (5,000 bootstraps within site and diagnosis); they do not
include the uncertainty from training on different people.

Further analyses: differential abundance, LASSO and XGBoost with nested tuning, SHAP, stability
selection, learning curves, re-test of a published panel, TOPSIS ranking and pathway enrichment.

## Results

### 1. Simple models travel best to a new hospital

![AUC on held-out hospitals](figures/05_auc.png)

Top 20 + logistic regression reached 0.85 (95% CI 0.79–0.90), LASSO 0.84 and XGBoost 0.80. Scaling
each hospital by its own values brought XGBoost up to 0.85. Calibration was poor: XGBoost predicted
26% AD in Sweden, where the truth was 48%.

### 2. A published three-protein panel holds up, but one protein does as well

![Re-test of the published panel](figures/08_replication.png)

The ALDOA/LDHB/PKM panel of van Zalm et al. (2023) scored 0.82 at unseen hospitals, close to the
0.83 they reported on this dataset. ALDOA alone also scored 0.82. Because that study already used
these people for validation, this is a stricter re-test rather than independent evidence.

### 3. Only four proteins are clearly more stable than chance

![Stability selection](figures/06_stability.png)

YWHAZ, YWHAG, SPP1 and SMOC1 were chosen by LASSO in more than 85% of 1,000 resamples. With
shuffled labels, the luckiest useless protein was typically chosen in 60%, so the usual 50%
threshold would have been misleading. In a TOPSIS ranking on five criteria, YWHAZ, YWHAG and ALDOA
stayed in the top 10 under all 1,000 random weightings.

### 4. The wrong background invents pathways

Random sets of CSF proteins gave an average of **123** "significant" pathways when compared with
the whole genome, and **0** when compared with the proteins actually measured. With the right
background, proteins higher in AD were enriched for glycolysis (sugar breakdown).

### Two predictions that failed

- **Choosing proteins using everyone did not inflate the 20-protein panel** (−0.018, 95% CI −0.067
  to +0.029), although with shuffled labels the same leak is plain to see.
- **Training on two hospitals was no better than on one** with the same number of people. Which
  hospital mattered more: a model trained on Berlin reached 0.90 in Magdeburg, one trained on
  Sweden 0.72.

## Limitations

- **Small:** 181 people from three hospitals, with no independent cohort.
- **Site, instrument and run date are confounded.** Sweden was run on a different instrument.
- **The label comes from tau and amyloid.** Proteins that track tau benefit even with tau removed.
- **It does not beat existing tests.** Tau alone scores 0.91–0.92 here, though it helps define the label.
- **Specificity is unknown.** Other dementias were not studied, and raised proteins may simply leak
  from damaged neurons.
- **The later rankings add no new evidence.** Stability, SHAP and TOPSIS all use the same people.

## Setup

Requires Python 3.12. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` records every installed
package, for an exact rebuild on Windows.

### Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

It needs no data download. Its risk score is a demonstration, not a medical test.

### Reproduce the analysis

```powershell
.\.venv\Scripts\python.exe run_all.py
```

This runs the scripts below in order, in about 30 minutes. The first one downloads the data, which are
not stored here (checksums in `data/sources.json`). All seeds are fixed. See the
[step-by-step guide](docs/how_to_run.md) for what each one shows.

| Script | Produces |
|---|---|
| `load_data.py` | Download and tables |
| `qc.py` | Quality control |
| `differential.py` | Protein differences |
| `naive.py` | Naive pipeline |
| `rigorous.py` | Rigorous pipeline and the cost of each mistake (about 9 min) |
| `check_leakage.py` | Extra check of the protein-selection leak (about 5 min) |
| `stability.py` | Stability selection |
| `learning_curve.py` | Learning curves (about 5 min) |
| `replication.py` | Published panel (about 6 min) |
| `topsis.py` | Candidate ranking |
| `pathways.py` | Pathway enrichment (uses the g:Profiler web service) |
| `final_panel.py` | Files used by the app |

`compare_paper.py` is optional: it needs the paper's Dataset EV4, saved by hand in
`data/raw/paper_supplement/`.

## Citations

- Bader JM, Geyer PE, Müller JB, et al. (2020). Proteome profiling in cerebrospinal fluid reveals
  novel biomarkers of Alzheimer's disease. *Molecular Systems Biology* 16: e9356.
  [doi:10.15252/msb.20199356](https://doi.org/10.15252/msb.20199356)
- van Zalm PW, Ahmed S, Fatou B, et al. (2023). Meta-analysis of published cerebrospinal fluid
  proteomics data identifies and validates metabolic enzyme panel as Alzheimer's disease biomarkers.
  *Cell Reports Medicine* 4: 101005.
  [doi:10.1016/j.xcrm.2023.101005](https://doi.org/10.1016/j.xcrm.2023.101005)
