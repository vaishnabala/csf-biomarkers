# Interview notes

One section per project step: what and why, biology, method, how to read the output, and three interview questions.

---

## Step 0: Setup

### (a) What we are doing and why

We create an isolated Python environment, a fixed folder structure and a README skeleton. This project claims that *other* pipelines give unreliable numbers, so ours has to be reproducible: anyone should be able to clone the repo and get the same AUCs.

| Folder | Contents |
|---|---|
| `data/raw` | Downloaded files, never edited by hand, not committed to git |
| `data/processed` | Cleaned tables that our code generates from `data/raw` |
| `src` | Reusable Python modules, where the real logic lives |
| `notebooks` | Exploration only |
| `figures` | Saved plots |
| `app` | Streamlit app |
| `docs` | These notes and the final write-up |

### (b) The biology in simple words

- **Alzheimer's disease (AD)** is the most common cause of dementia. Two proteins misbehave in the brain: **amyloid-beta** clumps *between* nerve cells (plaques), and **tau** clumps *inside* them (tangles). These changes start many years before memory loss.
- **Cerebrospinal fluid (CSF)** is the clear fluid around the brain and spinal cord. It touches the brain directly, so its protein content reflects what is happening there. It is collected by lumbar puncture (a needle in the lower back).
- **A biomarker** is something measurable that tells us about a disease. In AD, CSF **tau goes up** (released by damaged or stressed neurons) and CSF **amyloid-beta 42 goes down** (it is stuck in plaques, so less reaches the fluid).
- **Proteomics** measures many proteins at once. **Mass spectrometry** does this by cutting proteins into pieces (peptides) and weighing the pieces. The output is a table of people x proteins, where each number is an **intensity**, roughly "how much of this protein".
- **A cohort** is a group of people recruited at one place. Hospitals differ in how they collect, store and diagnose, so cohorts differ for reasons unrelated to disease.

Geospatial analogy: a cohort is like a region or sensor. A land-cover model that is validated on random pixels from the same scene looks great, then fails on a new region. Random CV across mixed cohorts has the same problem, and leave-one-cohort-out is the equivalent of spatial block CV.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| `venv` + pinned `requirements.txt` | Simple, and the exact versions are recorded | Conda (heavier), Docker (too slow for a one-day project) |
| Python 3.12 | Mature support across XGBoost, SHAP and numba | Python 3.14, the machine default, where compiled packages are more likely to fail |
| Python, not R | The focus is ML validation, where scikit-learn pipelines prevent leakage | R/limma, the field standard for differential abundance |
| One fixed random seed | Same splits and same numbers on every run | Unseeded runs |
| Modules in `src/` | The app and all analyses share one tested code path | Everything in notebooks, where cells can run out of order |

**Why validation matters so much here:** about 197 people but over 1,000 proteins (*p >> n*). With that many features, some will separate the groups by pure chance. If we choose features using everyone and *then* cross-validate, the test people have already influenced the model. That is **data leakage**, and it inflates AUC.

### (d) How to read the output

There is no plot in this step. Success means:

1. All packages import without errors.
2. The folder tree matches the table above.
3. `git log` shows a Step 0 commit and `git status` is clean.

### (e) Interview questions

**Q1. Describe your project in one minute.**

> Published biomarker studies often report very high accuracy, but many have few patients and thousands of features, so small pipeline mistakes can inflate results. I took a public CSF proteomics dataset on Alzheimer's disease, Bader et al. 2020, with about 197 people from several sites. I built a naive pipeline and a rigorous one, then added the mistakes back one at a time to measure how much each one inflates the AUC. It is a reproduction and extension. My contribution is the measurement of inflation, not a new biomarker.

**Q2. Why CSF and not blood? Isn't blood easier?**

> CSF is in direct contact with the brain, so brain-derived proteins are easier to detect. In blood they are heavily diluted, and the blood-brain barrier limits what gets through. The cost is that a lumbar puncture is invasive. Blood is now clinically realistic for specific markers, especially plasma p-tau217. CSF is still valuable for discovery, because it shows a broader range of brain biology.

**Q3. How did you make it reproducible, and what does that not guarantee?**

> I pinned package versions, fixed random seeds, kept raw data read-only, and generated every result from code. That gives *reproducibility*: same data and code, same answer. It does not give *replicability*, which is whether the finding holds in new people. For that I use leave-one-cohort-out validation, and I test a protein panel reported elsewhere.

---

## Step 1: Get the data

### (a) What we are doing and why

We find and download two tables, then join them:

1. **Protein matrix:** one intensity per protein per person.
2. **Sample annotations:** for each person, the diagnosis, cohort, age and sex.

Before any modelling we ask what the data can support: how many people, how balanced the groups are, and whether diagnosis is tangled up with cohort, age or sex.

### (b) The biology in simple words

- **Who counts as "AD"?** There are two ways to decide. A *clinical* diagnosis uses symptoms and memory tests. A *biochemical* diagnosis uses CSF amyloid and tau levels. They can disagree: some people have AD chemistry without symptoms, and some have dementia from another cause.
- **Who counts as "control"?** Healthy people rarely volunteer for a lumbar puncture. Controls are often patients who were investigated for something else, so "control" does not always mean "healthy".
- **Age and sex matter.** Age is the biggest risk factor for AD, and many CSF proteins change with age anyway. About two thirds of people with AD are women.
- **t-tau, p-tau, Abeta42** are the standard clinical CSF tests, measured by antibody-based assay, separately from the mass spectrometer.
- **MMSE** is a 30-point memory and thinking test. Lower is worse.
- **Protein names:** a gene name such as `MAPT` labels the protein made from that gene. MAPT is tau.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| Start from the processed protein table | The authors have already turned spectra into protein intensities | Raw spectra: very large files and days of computing |
| Cross-tabulate diagnosis x cohort | Reveals confounding directly | Looking only at overall class balance |
| Standardised mean difference (SMD) for age by diagnosis | Does not depend on sample size, so it measures *imbalance* | p-value only, which is small or large depending on n |
| Record file source and SHA-256 checksum | Proves which file version we analysed | Download and forget |

**Confounding:** a third variable linked to both the label and the features. If one hospital contributes most AD cases, a model can learn "which hospital" and appear to detect AD. *Geospatial analogy:* if all flooded images come from one satellite, the model learns the satellite.

**Circularity (incorporation bias):** if CSF tau helped *define* the AD label, using tau to *predict* the label is partly predicting the label from itself.

### (d) How to read the output

| Output | Good sign | Warning sign |
|---|---|---|
| Shape (people x proteins) | About 197 x 1,000+ | Very different numbers: wrong file or extra samples |
| Diagnosis x cohort table | Every cohort has a fair number of both groups | A cohort with only one group, where leave-one-cohort-out AUC cannot be computed |
| Class balance | Near 50:50 | Very uneven: accuracy becomes misleading (AUC less so) |
| Age SMD | Below 0.1 is balanced | Above 0.5: the model may be detecting age |

### (e) Interview questions

**Q1. How was AD defined in your dataset, and why does it matter?**

> I checked this before modelling, because the label limits what a model can claim. If labels are based on CSF amyloid and tau, the model predicts *AD biochemistry*, not dementia symptoms. Tau would then be a circular feature, so I would report performance with and without it.

**Q2. What is confounding, and how did you check for it?**

> A confounder is related to both the outcome and the predictors, so it can create a false association. Age is the classic one here, along with recruitment site. I cross-tabulated diagnosis by cohort and measured age and sex imbalance. I then adjust for them in the linear models and hold out whole cohorts in validation.

**Q3. Why not reprocess the raw mass-spec files yourself?**

> It takes specialist software and a lot of computing, and it would not answer my question, which is about the modelling stage. The trade-off is that I inherit the authors' choices. One matters in particular: proteins are often identified by combining information *across all samples*, so some sharing between train and test happens before I receive the table. I list that as a limitation.

---

### Step 1 results

| Site | People | AD | Control | Median age AD / control | Age SMD | AUC from age alone |
|---|---|---|---|---|---|---|
| Sweden | 60 | 29 | 31 | 73 / 71 | 0.26 | 0.56 |
| Magdeburg | 38 | 26 | 12 | 75.5 / 68.5 | 0.83 | 0.71 |
| Kiel | 16 | 0 | 16 | none / 32 | n/a | n/a |
| Berlin | 83 | 33 | 50 | 69 / 68 | 0.00 | 0.52 |
| **All** | **197** | **88** | **109** | **72 / 68** | **0.64** | **0.66** |
| All without Kiel | 181 | 88 | 93 | 72 / 70 | 0.39 | 0.61 |

197 people x 1,542 proteins, 21.2% missing. Age and sex are known for everyone.

**Four findings that shape the project**

1. **The label is circular for tau.** The paper calls someone AD if t-tau > 400 ng/L *and* (Abeta42 < 550 ng/L *or* Abeta42/40 ratio < 0.065). This rule reproduces all 181 labels that can be checked. So we predict *AD biochemistry*, and MAPT (tau) partly predicts itself.
2. **Kiel is a confounder.** Its 16 people are all controls, have a median age of 32, and had no tau or amyloid test. A model could score well on them by detecting youth.
3. **The published classifier shows a common leakage pattern.** From the paper's methods, a decision tree chose 14 proteins using the data later used for cross-validation. Our naive pipeline imitates this, so it is a realistic comparison.
4. **The sample matching is right.** Mass-spec tau agrees with the hospitals' separate tau test (Spearman 0.62). Mismatched rows would give about 0.

---
