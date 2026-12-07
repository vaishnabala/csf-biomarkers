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
