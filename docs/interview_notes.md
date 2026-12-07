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

## Step 2: Quality control (QC)

### (a) What we are doing and why

We clean the table and look for technical problems before trusting any biology: remove proteins that are mostly missing, put values on a log scale, make people comparable, fill the gaps, then check for site effects and blood contamination.

The cleaned table is for *exploration*. In Step 5 every step that learns from the data is re-fitted inside each training fold.

### (b) The biology in simple words

- **Why values are missing.** Mostly because the protein was too scarce for the machine to detect. So "missing" usually means "low", not "unknown". This is called **left-censored** data. *Geospatial analogy:* a sensor with a detection limit.
- **Why blood matters.** The lumbar puncture needle can nick a blood vessel. Blood is far richer in protein than CSF, so a tiny drop changes the sample. **Haemoglobin** (HBA1, HBB), the red protein in blood cells, reveals it.
- **Why it matters for us.** Two of our expected AD proteins, **SOD1** and **PARK7**, are also plentiful in red blood cells. A bloody sample could imitate an AD signal.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| log2 | Intensities are very skewed; a difference of 1 means a doubling | Raw values, where a few abundant proteins dominate |
| Drop proteins with > 30% missing | Too much of the column would be invented | Complete cases only, which loses many useful proteins |
| Median-centre each person | Corrects differences in total protein loaded, using only that person's data, so no leakage | Quantile normalisation, which forces everyone into the same distribution |
| Impute with a low value (the 1st percentile of that protein) | Matches "missing means low" | Mean or KNN imputation, which assumes missing at random and fills in values that are too high |
| PCA | Linear, fast, shows the largest sources of variation | t-SNE/UMAP, where distances between clusters are unreliable |

We test the left-censored assumption rather than assume it: scarce proteins should have more missing values.

### (d) How to read the output

| Plot | Good sign | Warning sign |
|---|---|---|
| Missingness vs abundance | Downward slope, so low-value imputation is justified | Flat: values are missing at random |
| Missingness per person | Similar bars | One person far above the rest: failed run |
| PCA by site | Colours mixed | Separate clouds: a site (batch) effect |
| PCA by diagnosis | Slight shift is expected | Perfect separation is suspicious: check it is not site |
| Haemoglobin by group | Same in AD and control | Different: blood may drive the results |

### (e) Interview questions

**Q1. How did you handle missing values, and why not use the mean?**

> In mass-spec proteomics a value is often missing because the protein was below the detection limit. The mean would replace a low value with a typical one and hide a real difference. I checked that missingness rises as abundance falls, then imputed low values. For per-protein tests I use observed values only, so imputation cannot create significance.

**Q2. What is a batch effect, and why not just remove it with ComBat?**

> It is technical variation from site, instrument or date. ComBat can help, but it is usually fitted on the whole dataset, which leaks test information. If site and diagnosis are linked, as they are here, it can also remove real signal or create false signal. I adjust for cohort in the linear models and hold out whole cohorts in validation.

**Q3. How would blood contamination affect your results?**

> Blood adds proteins that are not from the brain, including SOD1 and PARK7, which also appear in AD signatures. I used haemoglobin as a contamination marker, compared it between groups, and checked whether findings hold without the contaminated samples. I flag samples rather than deleting them automatically, so the choice is transparent.

---

### Step 2 results

Main analysis: **181 people** (88 AD, 93 control; Kiel left out). The 30% filter keeps **1,105 of 1,542 proteins**, with 6.1% of the remaining values imputed. Figures: `02_missingness.png`, `02_pca.png`, `02_blood.png`.

1. **Low-value imputation is justified.** Scarce proteins are missing far more often (Spearman -0.75).
2. **The site effect is much bigger than the disease effect.** Site explains 19.5% of all protein variation, diagnosis 2.6%. (By chance alone, about 1.1% and 0.6%.) Each site was also run on its own date, and Sweden on a different instrument, so "site" means hospital + instrument + date. These cannot be separated.
3. **Blood does not explain AD.** Haemoglobin is the same in AD and control after adjusting for site (p = 0.97), and is unrelated to SOD1 (0.01) and PARK7 (0.04). The 19 people with the most haemoglobin are flagged for a sensitivity check in Step 3.
4. **A hidden pattern to watch.** Within sites, the main pattern runs from *blood plasma* proteins (albumin, HPX, APOA1) to *brain* proteins (NRCAM, NCAN, neurexins). People with AD sit 0.65 SD towards the brain end (p = 8e-6). Many proteins therefore shift together, so a significant protein is not automatically specific to AD.

**A mistake I caught.** I first scored haemoglobin relative to each site's own average. That flagged only Berlin, the site with the *least* blood, because its typical level is so low. A relative score hides a problem shared by a whole site. Absolute levels fixed it. (Good answer to "tell me about a mistake you made".)

---

## Step 3: Differential abundance

### (a) What we are doing and why

For each of the 1,105 proteins we ask: is its level different in AD, after accounting for site, age and sex? This gives a ranked list of candidates and checks that our data behaves as the literature says it should.

### (b) The biology in simple words

- **MAPT (tau):** holds up the internal skeleton of neurons. Damaged neurons release it. *Circular here*, because tau helped define the label.
- **SOD1:** an antioxidant that mops up harmful oxygen by-products. Raised in AD CSF in several studies.
- **PARK7 (DJ-1):** protects cells from oxidative stress. Known from inherited Parkinson's disease.
- **PKM, ALDOA, LDHB:** enzymes that break down sugar for energy (glycolysis). Raised in AD CSF, possibly because of cell damage or changed energy use.

These are our **positive controls**: if they do not come up, something is wrong with the pipeline.

### (c) Method choices and alternatives

Model for each protein: `log2(level) ~ diagnosis + site + age + sex`

| Choice | Why | Alternative rejected |
|---|---|---|
| Linear model | Adjusts for confounders | t-test, which would mix site and age with disease |
| Observed values only | Imputed values could create false significance | Testing imputed data |
| Benjamini-Hochberg FDR at 5% | Of the proteins we call significant, about 5% are expected to be false | Bonferroni, which is too strict for discovery |
| Ordinary least squares | With 181 people, each protein's variance is well estimated | limma, which helps most with very small samples |

**Why correct for multiple testing?** 1,105 tests at p < 0.05 give about 55 "significant" proteins even if nothing is real.

### (d) How to read the volcano plot

- Each dot is a protein. **Right** = higher in AD, **left** = lower. **Higher up** = stronger evidence.
- x-axis is log2 fold change: 1 = doubled, 0.3 = about 23% higher.
- Interesting proteins are in the **upper corners**. Very lopsided plots mean many proteins moved together, which the Step 2 brain-plasma pattern could cause.

### (e) Interview questions

**Q1. What is FDR, and how is it different from a p-value?**

> A p-value is about one test: how surprising is this result if there is no effect? FDR is about the list: what share of my discoveries are probably false? With over a thousand tests, about 55 would pass p < 0.05 by chance, so I control the FDR at 5%.

**Q2. Why adjust for age, sex and site? Could adjusting ever be wrong?**

> They affect protein levels and differ between the groups, so they can create false associations. But adjusting for something *caused by* the disease removes real signal. For example, I would not adjust for neuron damage, because it lies on the path from AD to the protein. I use adjustment for such variables only as a sensitivity check.

**Q3. If a protein is highly significant, is it a good biomarker?**

> Not necessarily. Significance says the group averages differ, and with enough people even a tiny difference is significant. A biomarker must separate individuals, so overlap matters, and it must work in new cohorts. That is why I go on to cross-validated AUC.

---

### Step 3 results

**262 of 1,105 proteins differ at 5% FDR** (144 higher in AD, 118 lower). Figure: `03_volcano.png`.

| Protein | Rank | Change in AD | FDR |
|---|---|---|---|
| MAPT (tau) | 1 | +124% | 3e-17 |
| ALDOA | 2 | +33% | 9e-13 |
| PKM | 6 | +35% | 2e-11 |
| SOD1 | 14 | +23% | 7e-7 |
| LDHB | 79 | +12% | 0.003 |
| PARK7 | 91 | +16% | 0.004 |

1. **The paper's finding reproduces.** Of its 40-protein AD signature, 38 pass our missing-value filter and all 38 are significant here. Same data, so this confirms our *processing*; it is not independent replication.
2. **Positive controls work.** MAPT and SOD1 rank high. PARK7 is significant but only 91st, so "top-ranked" would be an overstatement.
3. **The method does not invent hits.** Shuffling the AD labels within each site 100 times gave 0 significant proteins in 96 of them, and at most 2.
4. **Blood is not the cause.** Without the 19 people with most haemoglobin, 193 of the 262 hits remain, and fold changes correlate 0.98. Some loss is expected with fewer people.
5. **Many hits share one cause.** After also adjusting for the brain-plasma pattern, only 42 proteins are significant. Most proteins *lower* in AD are blood-plasma proteins (antibodies, ceruloplasmin). But this adjustment may be too strict, because AD itself could cause the pattern. Report both numbers.

**Be careful:** "79% of hits go the same way in all three sites" is not independent evidence, because the hits were chosen using those same sites.

---

## Step 4: The naive pipeline

### (a) What we are doing and why

We build the classifier the *wrong* way on purpose, making mistakes that are common in published work. Its AUC is the "too good" number that Step 5 will correct.

| Mistake | Why it is wrong |
|---|---|
| Clean, impute and scale using everyone | Test people influence the training data |
| Choose the best proteins using everyone | Test labels help choose the features. Usually the most serious leak |
| Random 5-fold CV | Every site is in both train and test, so a new hospital is never tested |
| Keep tau (MAPT) | Circular: tau defines the label |
| Keep Kiel (197 people) | Young controls make the task too easy |

### (b) The biology and clinical meaning

A false positive is not harmless. Someone wrongly told they have AD may face severe anxiety and unnecessary tests. New anti-amyloid drugs (lecanemab, donanemab) can also cause brain swelling or bleeding, so they should only go to people who truly have AD. An inflated AUC hides these errors until real patients are affected.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| AUC | Does not depend on a cut-off; not distorted by class imbalance | Accuracy, which depends on both |
| Top 20 proteins by t-test | A common filter; number fixed in advance | Tuning the number, which adds another leak |
| Logistic regression and XGBoost | One linear, one non-linear; the paper used XGBoost | Deep learning, which needs far more people |
| 20 repeats of 5-fold CV | Shows how much AUC depends on a lucky split | One split |
| **Shuffled-label test** | With random labels an honest pipeline must score about 0.5; anything higher is pure leakage | Trusting the AUC alone |

### (d) How to read the output

- **AUC** = chance that a random person with AD scores higher than a random control. 0.5 = coin flip, 1.0 = perfect.
- **ROC curve:** the closer to the top-left corner, the better.
- **Shuffled-label histogram:** centred on 0.5 = honest. Centred well above 0.5 = the pipeline finds "signal" in noise.

### (e) Interview questions

**Q1. What is data leakage? Give an example from your project.**

> Information from the test set reaching the model during training. My naive pipeline selects the top 20 proteins using all people before cross-validation, so test labels have already influenced which features exist. To prove it, I ran it on shuffled labels, where the honest answer is 0.5.

**Q2. Cross-validation is meant to prevent overfitting. Why did it not help?**

> It only protects the steps *inside* the loop. Feature selection happened before the loop, so the damage was already done. The fix is to put every step that learns from data into the pipeline, so it is re-fitted on each training fold.

**Q3. Does a high AUC mean the test is clinically useful?**

> No. AUC measures ranking. A clinic also needs calibrated probabilities, a sensible cut-off, and good predictive value at its own disease rate. It also has to add something beyond existing tests, such as tau and amyloid.

---

### Step 4 results

197 people, 1,102 proteins after the filter, top 20 chosen using everyone. Figure: `04_naive.png`.

| | AUC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Naive logistic regression | **0.92** | 86% | 83% | 89% |
| Naive XGBoost | 0.91 | 85% | 81% | 88% |
| Paper's XGBoost (published) | 0.91 | 85% | 82% | 87% |

1. **The naive pipeline lands almost exactly on the published AUC and accuracy**, so it is a fair stand-in for the original classifier.
2. **Proof of leakage.** On *shuffled* labels, where there is nothing to find, it still scores **AUC 0.69** (95% of runs 0.60 to 0.79). Moving protein selection inside CV gives 0.50, as it should.

**Do not over-claim.** The 0.69 does *not* mean the real AUC is inflated by 0.19. Leakage matters most when there is no true signal. Here the signal is strong, so the true inflation may be much smaller. Step 5 measures it.

---

## Step 5: The rigorous pipeline, and the cost of each mistake

### (a) What we are doing and why

This is the core of the project. First we build the classifier properly. Then we add the mistakes back one at a time and measure how much each one changes the AUC.

**Plan fixed before seeing any results:**

- 181 people (no Kiel), no MAPT, all learning inside the training folds.
- **Leave-one-cohort-out (LOCO):** train on two sites, test on the third, three times.
- **Headline number:** the mean of the three site AUCs. Every variant uses this same measure, so the comparison is fair.
- **Strict scaling:** the test site is scaled with training values, as if patients arrived one at a time. Scaling each site by its own values is a secondary analysis.
- **Mistake comparison:** one simple model throughout (top 20 proteins + logistic regression), so only the mistake changes.

### (b) The biology and clinical meaning

- LOCO asks the clinically important question: *would this test work at a hospital it has never seen?*
- **Calibration:** if the model says "80% chance of AD", do 80 of 100 such people have it? A model can rank people well and still give misleading probabilities, for example if a new hospital's instrument reads higher overall.
- **Removing tau** asks: is there AD information in CSF *beyond* what doctors already measure?

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| LOCO | Tests a new hospital | Random CV, which only tests new people from known hospitals |
| LASSO | Sets most protein weights to exactly zero, giving a short readable panel | Ridge, which keeps all proteins |
| XGBoost | Can find non-linear patterns | Random forest: similar idea |
| Nested CV | Inner loop tunes, outer loop tests, so tuning never sees the test site | Tuning and testing on the same folds |
| Bootstrap 95% CI | No distribution assumption | A single AUC with no uncertainty |
| SHAP | Shows how much each protein pushes each person's score | XGBoost's built-in importance, which is often inconsistent |

### (d) How to read the output

- **AUC by site:** similar values = generalises. One much lower = fails at that hospital.
- **Inflation chart:** each bar is the AUC change from one mistake. A CI that includes 0 means no clear effect.
- **Calibration plot:** on the diagonal = trustworthy. Below it = over-estimates risk.
- **SHAP plot:** proteins sorted by influence. Each dot is a person; right = pushed towards AD; colour = protein level. SHAP explains the *model*, not what *causes* AD.

### (e) Interview questions

**Q1. Why leave-one-cohort-out and not random CV?**

> Random CV puts people from every hospital in both train and test, so it never asks whether the model works somewhere new. Site explained far more protein variation than diagnosis in my data, so that matters. It is the same reason geospatial work uses spatial block CV.

**Q2. What is nested CV and why do you need it?**

> Two loops. The inner one picks settings, such as the LASSO penalty, using training data only. The outer one tests the finished model. If I tuned and tested on the same folds, I would be reporting the luckiest setting.

**Q3. What are the limits of your validation?**

> Only three sites, so I cannot say much about hospitals in general. My bootstrap CIs cover uncertainty in the test people, not variation between sites or in training. And the mass-spec software normalised all samples together before I received them, so the sites are not perfectly independent.

---

### Step 5 results

**Headline: honest AUC 0.85 (95% CI 0.79 to 0.90). Naive AUC 0.92. Inflation +0.07 (0.02 to 0.12).**

Put another way: the naive pipeline suggests 8% of AD-control pairs are ranked the wrong way round. The honest figure is 15%, almost double.

#### Models tested on a hospital they never saw

| Model | Sweden | Magdeburg | Berlin | Mean (95% CI) |
|---|---|---|---|---|
| LASSO | 0.80 | 0.92 | 0.81 | **0.84** (0.78-0.89) |
| XGBoost | 0.85 | 0.82 | 0.74 | **0.80** (0.73-0.87) |
| Top 20 + logistic | 0.84 | 0.91 | 0.80 | **0.85** (0.79-0.90) |
| XGBoost, each site scaled by its own values | 0.85 | 0.87 | 0.84 | 0.85 (0.79-0.91) |
| Age and sex only | 0.59 | 0.71 | 0.51 | 0.60 (0.51-0.69) |

#### Change in AUC from each mistake (top 20 + logistic)

| Mistake | Change | 95% CI | Clear effect? |
|---|---|---|---|
| Keep tau | +0.030 | +0.012 to +0.054 | Yes |
| Random CV | +0.021 | -0.020 to +0.064 | No |
| Keep Kiel | -0.003 | -0.033 to +0.028 | No |
| Clean and scale on everyone | -0.003 | -0.024 to +0.018 | No |
| Choose proteins on everyone | -0.018 | -0.067 to +0.029 | No |
| **All five together** | **+0.070** | **+0.020 to +0.121** | **Yes** |

1. **Mistakes compound.** Single effects add up to about +0.03, but together they give +0.07. Kiel does nothing alone, yet adds about +0.04 once the other four mistakes are present, probably because random CV lets the model train on other Kiel people.
2. **Choosing proteins on everyone was not the big problem here,** against expectation. I checked for a bug: on shuffled labels the leak clearly appears (0.65 vs 0.50). On real labels it depends on panel size: +0.05 to +0.06 for 5-10 proteins, about zero for 20 or more. (That sweep was done after seeing the result, so it is exploratory.)
3. **Simple models travelled best.** XGBoost splits on fixed thresholds, which break when a new site's values are shifted. A shift moves everyone's score equally in a linear model, so the ranking survives. Scaling each site by its own values rescued XGBoost (0.80 to 0.85).
4. **Probabilities cannot be trusted at a new hospital.** XGBoost predicted 26% AD in Sweden (truth 48%) and 61% in Berlin (truth 40%). LASSO predicted 84% in Magdeburg (truth 68%). Good ranking, poor calibration: local recalibration is needed.
5. **Tau alone beats our panels:** AUC 0.91 to 0.92 at every site. That is expected, because tau defines the label. It means the panel should *not* be sold as better than existing tests.
6. **SHAP:** the top proteins are YWHAZ, YWHAG and YWHAE (the **14-3-3** family, released by damaged neurons), then ALDOA (sugar metabolism) and SMOC1 (linked to amyloid plaques). One to distrust: **MB** (myoglobin), a muscle protein with no obvious brain role.
7. **The rigorous pipeline is honest:** shuffled labels give 0.50.

---

## Step 6: Stability selection

### (a) What we are doing and why

In Step 5, LASSO chose 6, 70 and 22 proteins depending on which site was held out. So which proteins are dependable? We repeat the selection on 1,000 resampled versions of the data and count how often each protein is chosen.

### (b) The biology in simple words

A biomarker that appears only in one particular sample of people is no use to a clinic. Many earlier biomarker panels failed in this way. Proteins also work in families: YWHAZ, YWHAG and YWHAE are near-copies (14-3-3 proteins) that rise together, so LASSO may pick a different one each time. A *low* count can therefore mean "has a twin", not "unimportant".

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| 1,000 bootstraps within site and diagnosis | Keeps the mix of sites and cases constant | Plain bootstrap, where the mix varies |
| Scale proteins within each site | Otherwise we may select proteins that mark the *site* | Global scaling |
| LASSO with one fixed penalty (about 20 proteins per run) | Counts are comparable between runs | Re-tuning each time, so panel size varies (6 to 70) |
| Shuffled-label comparison | Shows how often a useless protein gets chosen by luck | An arbitrary cut-off alone |
| Report protein families too | Fixes the "twin" problem | Single proteins only |

### (d) How to read the output

Bar chart: share of the 1,000 runs that chose each protein. **Above 80%** = very stable; **50-80%** = fairly stable; **below the shuffled-label line** = no better than luck.

### (e) Interview questions

**Q1. What is stability selection and why use it?**

> LASSO on one dataset gives one panel, which can change a lot with slightly different people. I repeat it on 1,000 resamples and keep proteins chosen consistently. It separates dependable signals from accidents of the sample.

**Q2. How does LASSO behave with correlated features?**

> It tends to keep one and drop the others, almost arbitrarily. Selection frequency is then split between them and each looks unimportant. I also group strongly correlated proteins and count how often *any* member is chosen. Elastic net is an alternative.

**Q3. Does a 100% selection frequency prove a protein is a real AD biomarker?**

> No. It shows the result is stable *within this dataset*. A bias shared by everyone, such as how the label was defined, would be just as stable. Proof needs independent data.

---

### Step 6 results

Each run chose 19 proteins on average (95% of runs: 13 to 26). Figure: `figures/06_stability.png`.

| Protein | Chosen in | What it is |
|---|---|---|
| YWHAZ | 91% | 14-3-3 protein, abundant in neurons |
| YWHAG | 88% | 14-3-3 protein, abundant in neurons |
| SPP1 (one form) | 88% | Osteopontin, linked to inflammation and immune cells |
| SMOC1 | 86% | Found around amyloid plaques, a well-known CSF marker of AD |
| YWHAE | 82% | 14-3-3 protein (borderline, see below) |
| ALDOA | 80% | Sugar-burning enzyme, part of the published panel (Step 8) |

All six are higher in AD. The next one, GOT2, drops to 60%.

**How many of these could be luck?** (200 label shuffles, same panel size)

| Chosen in more than | Real labels | Shuffled labels (average) |
|---|---|---|
| 30% of runs | 17 proteins | 6.9 |
| 50% of runs | 11 proteins | 1.5 |
| 80% of runs | 5 proteins | 0.07 |

1. **The usual 50% rule is too generous here.** With shuffled labels, the luckiest of 1,104 useless proteins was typically chosen in 60% of runs, and above 82% in 5% of shuffles. The chance limit is therefore 82%, not 50%.
2. **Why useless proteins can look stable:** every bootstrap reuses the same 181 people, so a coincidence in those people repeats in every resample. Stability is not truth.
3. **Only YWHAZ, YWHAG, SPP1 and SMOC1 are clearly above the limit.** YWHAE (82.5%) sits on it and ALDOA (80.0%) just below.
4. **YWHAE needs caution:** in Sweden it was undetected in 55% of controls but 17% of AD cases, so part of its signal comes from how missing values are filled.
5. **SPP1 needs caution:** we measured three forms and only one is stable (88%, against 10% and 1%).
6. **PKM shows the twin problem:** it ranks 6th in Step 3 but is chosen in only 19% of runs, because it carries the same information as YWHAZ (correlation 0.72) and ALDOA (0.70). LASSO keeps those instead.

**Correction to the plan above:** I expected the 14-3-3 proteins to replace each other. They do not: their correlations are moderate (0.40 to 0.57) and all three are chosen together. Grouping proteins into families (correlation at least 0.7) changed almost nothing.

---

## Step 7: Learning curve

### (a) What we are doing and why

We retrain the model with fewer people (20, 30, 40 ... 98) and always test it on an unseen hospital. If AUC is still climbing at 98, more people should help. If it is flat, something else limits us. We also ask a second question: with the *same number* of people, is it better to take them from one hospital or two?

### (b) The biology and clinical meaning

A CSF sample needs a lumbar puncture (a needle in the lower back), so every person is costly to recruit. The learning curve tells a funder whether to spend on more patients or on more hospitals.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| Test on the held-out site | Same honest measure as Step 5 | Random CV, which flatters |
| 100 random subsets per size, balanced by site and diagnosis | One subset could be lucky | A single curve |
| Stop at 98 people | The largest size available for all three held-out sites | Using each site's own maximum, so the curve mixes different tests |
| Top 20 + logistic, and XGBoost | Does the complex model need more data? | One model only |
| No long-range extrapolation | Guessing AUC at 1,000 people from 98 is unreliable | Fitting a curve far beyond the data |

### (d) How to read the output

x = training people, y = mean AUC on unseen hospitals, band = middle 80% of the random subsets. Rising at the right edge = more data would help. Flat = more of the same data would not. The band narrows on the right partly because large subsets share most of their people, so it is not a confidence interval.

### (e) Interview questions

**Q1. What does a learning curve tell you?**

> Whether performance is limited by the amount of data. Still rising means collect more. Flat means the limit is elsewhere, such as hospital differences, noisy labels or the features.

**Q2. Would you rather have 100 more people from one hospital, or 50 from each of two new ones?**

> For a test meant to work anywhere, I expect new hospitals to help more, because the model must see between-hospital variation to learn to ignore it. I test that here with the training size held equal.

**Q3. Why not extrapolate to 1,000 people?**

> The curve's shape beyond 98 is an assumption. Different curves that fit equally well here can disagree far out. I would only describe the trend.

---

### Step 7 results

Figure: `figures/07_learning_curve.png`. Mean AUC on unseen hospitals:

| Training people | 20 | 30 | 40 | 60 | 80 | 98 |
|---|---|---|---|---|---|---|
| Top 20 + logistic | 0.72 | 0.76 | 0.78 | 0.80 | 0.82 | 0.83 |
| XGBoost (fixed settings) | 0.67 | 0.70 | 0.73 | 0.77 | 0.78 | 0.78 |

1. **More people should still help, but each gain is smaller.** Doubling from 20 to 40 gave +0.065; from 40 to 80, +0.040. From 60 to 98 it still rose by 0.029 (95% CI 0.013 to 0.046). These intervals resample the test people only, so they are somewhat too narrow.
2. **The simple model wins at every size.** At 98 people the gap is 0.05 (95% CI 0.01 to 0.09). XGBoost is flat from 80 to 98.
3. **It depends on the hospital.** Sweden is flat after about 40 people. Magdeburg and Berlin keep rising.
4. **My prediction about hospitals was not supported.** With 24 training people, two hospitals were no better than one: -0.009 (95% CI -0.021 to +0.002).
5. **Which hospital matters more than how many.** Testing on Magdeburg with 56 training people: 0.90 when trained on Berlin, 0.72 when trained on Sweden. Sweden was measured on a different instrument, but it also differs in run date and patients, so the cause cannot be separated.
6. **Putting each hospital on its own scale** moved the two-hospital effect to +0.008 (95% CI -0.002 to +0.017): still not clear. It did not rescue training on Sweden (0.71), so a simple shift in level is not the explanation. This check was added after seeing result 4.

**Updated answer to Q2 (more people or more hospitals?):**

> I expected more hospitals to help, but my data did not show it. With only three hospitals and 24 training people I could not see a benefit. What mattered was which hospital: one measured on a different instrument transferred poorly to the others. So I would ask for more people on one standard measurement protocol, and still test on a new hospital.

---

## Step 8: Replication of a published panel (ALDOA, LDHB, PKM)

### About the paper, read before planning

van Zalm et al. 2023, *Cell Reports Medicine* 4, 101005. They re-analysed published CSF studies: 21 candidates from seven datasets, narrowed to three with an eighth, then validated in two more: Johnson et al. 2020 and **Bader et al. 2020, which is our data**.

- **So Step 8 is a re-test, not new evidence.** The three proteins were chosen without our data, which is good. But the authors have already tested them on these same people.
- **Do not call it "the UCL paper".** It was led from Boston Children's Hospital / Harvard and Maastricht. UCL is one of several affiliations of one co-author.
- Their result on our data: ALDOA 0.81, LDHB 0.78, PKM 0.73, all three together 0.83. They used all 197 people, so Kiel's young controls were included.

### (a) What we are doing and why

Three questions. Can we reproduce their numbers? Does the panel hold up under our stricter rules (no Kiel, unseen hospital)? Is it better than three other AD-related proteins picked at random?

### (b) The biology in simple words

All three are enzymes of glycolysis, the process by which cells break down sugar for energy. They normally sit *inside* cells. When neurons are damaged they leak into the CSF, so high levels may simply mean "brain cells are being damaged". AD brains also use sugar abnormally, so a second explanation is a real change in metabolism. CSF levels cannot tell the two apart.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| First copy their setup (197 people) | Shows whether our data handling matches theirs | Going straight to our version, so a difference could have any cause |
| Then logistic regression on 3 proteins, tested on unseen hospitals | Same honest measure as Step 5, so directly comparable | Their single AUC over everyone |
| Compare with 1,000 random trios from our 262 significant proteins | So many proteins differ in AD that almost any trio may work | Only comparing with 0.5 |
| Main form of PKM (P14618) | We measured two forms; chosen in advance | Picking whichever scores higher |

The random trios have an unfair advantage: their 262 proteins were found significant using these same people. Beating them is therefore impressive, and losing is not conclusive.

### (d) How to read the output

Left: AUC of the panel next to single proteins and our Step 5 models. Right: histogram of the random trios with a line for the published panel. Line far right = the panel is special. Line in the middle = it is about as good as any AD-related trio.

### (e) Interview questions

**Q1. Is this an independent replication?**

> Only partly. The proteins were chosen on other datasets, so selection is independent. But the authors already used this dataset for validation. What I add is stricter testing: no young controls, unseen hospitals, and a random-panel comparison.

**Q2. Why compare with random panels?**

> Because beating 0.5 is a low bar. A quarter of our proteins differ in AD, so many trios will predict it. In cancer research, random gene sets were shown to perform as well as many published signatures (Venet et al. 2011).

**Q3. Why might sugar-burning enzymes be raised in AD?**

> Either damaged neurons leak their contents, or the brain's energy use changes. CSF alone cannot separate them. Leakage would also occur in other brain diseases, so the panel may not be specific to AD.

---

### Step 8 results

Figure: `figures/08_replication.png`.

**1. Reproducing the paper (197 people)**

| | Paper | Ours |
|---|---|---|
| ALDOA | 0.81 | 0.81 |
| LDHB | 0.78 | **0.68** |
| PKM | 0.73 | **0.78** |
| All three | 0.83 | 0.82 |

ALDOA and the panel match. LDHB and PKM do not, and the paper's text may have a slip. Elsewhere it says the three proteins average 0.74 to 0.84 over the two validation datasets. With its stated values the lowest average would be 0.78; with our LDHB value it is 0.74. We have not checked their code, so say "I could not reproduce those two values", not "they made an error". Our panel value is also in-sample (fitted and tested on the same people), while theirs was trained on the Johnson data.

**2. Unseen hospitals, no Kiel**

| | Sweden | Magdeburg | Berlin | Mean (95% CI) |
|---|---|---|---|---|
| Top 20 + logistic (Step 5) | 0.84 | 0.91 | 0.80 | 0.85 (0.79-0.90) |
| **Published panel** | **0.93** | **0.78** | **0.74** | **0.82 (0.75-0.88)** |
| ALDOA alone | 0.95 | 0.78 | 0.74 | 0.82 (0.76-0.88) |
| PKM alone | 0.93 | 0.77 | 0.74 | 0.81 (0.74-0.88) |
| LDHB alone | 0.67 | 0.66 | 0.69 | 0.67 (0.58-0.76) |

- **The panel holds up:** 0.82 at unseen hospitals, close to the published 0.83. The naive model fell from 0.92 to 0.85. A panel fixed in advance on other data has little room to overfit.
- **It is not clearly worse than our 20 proteins:** difference -0.03 (95% CI -0.09 to +0.03).
- **But ALDOA alone does just as well** (difference -0.005, 95% CI -0.04 to +0.03). We see no gain from LDHB or PKM.
- **The average hides a lot:** excellent in Sweden (0.93), modest in Berlin (0.74).

**3. Random trios:** the panel beats 98% of 1,000 random trios of significant proteins (typical trio 0.70), although those trios were chosen with an advantage. So it is better than a random AD-related set, mostly because ALDOA and PKM are individually strong.

**4. Support for Step 6:** the paper reports that the best single protein across its two validation datasets was **YWHAZ**, which is also our most stable protein. One of those datasets is ours, so this is partial support.

---

## Step 9: Ranking the candidates with TOPSIS

### (a) What we are doing and why

We now have five views of each protein: effect size, FDR, agreement between hospitals, SHAP importance and selection frequency. They disagree: PKM is strong in Step 3 but weak in Step 6. TOPSIS combines them into one ranking for deciding which proteins to study next.

### (b) The biology and clinical meaning

Turning a candidate into a lab test is slow and expensive, so only a few can be followed up. A shortlist must be justified openly rather than by picking favourites.

### (c) Method choices and alternatives

TOPSIS imagines a perfect protein (best on every criterion) and a worst one. Each real protein scores by how close it is to perfect and how far from worst: 0 to 1. It is the same method used for site-suitability ranking in GIS.

| Choice | Why | Alternative rejected |
|---|---|---|
| TOPSIS | Easy to explain, uses actual values | Averaging ranks, which loses the size of differences |
| Candidates: the significant proteins, without tau | Only realistic candidates; tau defines the label | All 1,104 |
| Equal weights as the main result | No clinical basis for anything else | Weights from a gut feeling |
| 1,000 random weightings | Shows which positions do not depend on our weights | One ranking presented as fact |
| Hospital agreement = the *smallest* effect among the 3 sites | A protein is as reliable as its worst hospital | Average, which hides a failure |
| Also drop each criterion in turn | Effect size and FDR nearly duplicate each other, so they count double | Ignoring the overlap |

### (d) How to read the output

Left: proteins by TOPSIS score (1 = best on everything). Right: in how many of the 1,000 random weightings each protein stays in the top 10. Near 100% = a safe pick whatever we value most.

### (e) Interview questions

**Q1. Why TOPSIS?**

> I had five criteria that disagreed and needed one transparent shortlist. TOPSIS scores each protein by its distance from an ideal and a worst case. I knew it from spatial decision problems, and the weights are explicit, so anyone can challenge them.

**Q2. How did you choose the weights?**

> Equal weights, because I had no clinical basis for others. Then I tried 1,000 random weightings and report which proteins stay in the top 10.

**Q3. Does a top TOPSIS score validate a biomarker?**

> No. All five criteria come from the same 181 people, so TOPSIS organises the evidence but adds none. It tells me what to test next, not what is true.

---

### Step 9 results

261 candidates (262 significant proteins without tau). Figure: `figures/09_topsis.png`.

| Rank | Protein | Score | In top 10 under random weightings |
|---|---|---|---|
| 1 | YWHAZ | 0.98 | 100% (ranked 1st in at least 95%) |
| 2 | YWHAG | 0.66 | 100% |
| 3 | ALDOA | 0.56 | 100% |
| 4 | YWHAE | 0.53 | 75% |
| 5 | SMOC1 | 0.47 | 95% |
| 6 | SPP1 | 0.42 | 86% |
| 7 | GDA | 0.41 | 91% |
| 8 | HPRT1 | 0.34 | 58% |
| 9 | PKM | 0.33 | 52% |
| 10 | GOT2 | 0.31 | 54% |

1. **YWHAZ is first under every alternative tested:** each criterion dropped in turn, a different scaling, and a plain average of ranks.
2. **Safe picks: YWHAZ, YWHAG and ALDOA.** SMOC1, GDA and SPP1 are strong but depend a little on the weights.
3. **YWHAE is a false comfort.** Its 4th place comes from SHAP and selection frequency, both model-based. Its smallest hospital effect is near zero (Sweden, the hospital where it is often undetected), and it falls to 44th with a plain average of ranks.
4. **Effect size and FDR are almost the same criterion** (correlation 0.97), so equal weights count them double. Dropping either leaves at least 8 of the top 10 unchanged.
5. **LDHB, from the published panel, ranks 105th.** PKM is 9th and ALDOA 3rd.
6. **Places 8 to 10 are nearly a coin toss** (52-58%). Never defend exact positions there.

---

## Step 10: Pathway enrichment

### (a) What we are doing and why

We have a list of proteins that change in AD. Do they share a job? We give the lists to g:Profiler, which checks whether any biological process contains more of our proteins than chance would give.

### (b) The biology in simple words

A pathway is a team of proteins doing one job, such as breaking down sugar. One changed protein may be luck; ten from one team point to a process. We test proteins that go **up** and **down** separately, because they may tell different stories.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| Background = the proteins we measured | CSF is naturally full of secreted and nerve proteins, so *any* CSF list looks "enriched" against the whole genome | Whole genome, a common mistake |
| Show both backgrounds | Same theme as the project: how much does a common mistake inflate results? | Only the correct one |
| Random lists of the same size | Shows how many pathways appear for a meaningless list | Trusting p-values alone |
| All significant proteins, up and down separately | Enough proteins for a fair test | The top 10 only, too few |
| g:SCS correction | Pathways overlap heavily; built for this | Bonferroni, too strict |

### (d) How to read the output

Dot plot: each row a pathway, further right = stronger evidence, bigger dot = more of our proteins. Second chart: number of "significant" pathways with the wrong and the right background, for real and random lists. Many pathways from random lists = the method is fooling us.

### (e) Interview questions

**Q1. Why does the background matter?**

> Enrichment asks "more than expected from what?". My method could only ever detect about 1,100 CSF proteins. Against the whole genome, even random CSF proteins look enriched, because CSF itself is unusual. The background must be what could have been detected.

**Q2. Does enrichment show that a pathway causes AD?**

> No. Proteins can appear in CSF because cells died and leaked, not because the pathway misbehaved. It is a hypothesis to test in other data.

**Q3. What is the main weakness of pathway analysis?**

> Databases favour well-studied proteins, pathways overlap, and results depend on the cut-off for the input list. I read it as a summary rather than a test.

---

### Step 10 results

Figures: `figures/10_pathways.png`, `figures/10_background.png`. Background: 1,069 measured genes.

**How many pathways look "significant"?**

| List | Whole genome (wrong) | Measured proteins (right) |
|---|---|---|
| Higher in AD (140 genes) | 277 | 56 |
| Lower in AD (117 genes) | 160 | 18 |
| **Random CSF proteins (140 genes, average of 20)** | **123** | **0** |

1. **The wrong background invents results.** Completely random CSF proteins gave 78 to 200 "significant" pathways each time. With the right background, all 20 random lists gave none.
2. **Higher in AD: sugar breakdown (glycolysis).** 13 of the 14 measured proteins in the KEGG glycolysis pathway are raised, including ALDOA, PKM, LDHA and LDHB. This agrees with the published panel. "Cytosol" (the inside of cells) is also enriched, which fits leakage from damaged cells.
3. **Lower in AD: blood and immune proteins** (antibodies, complement, albumin). Do **not** say "the immune system is weaker in AD". All are abundant in blood, so this probably reflects the brain-versus-blood mix of the samples seen in Step 2.
4. **The check supports that reading.** After adjusting for the brain-versus-blood mix, glycolysis remains (adjusted p = 0.01), but no pathway remains for the lowered proteins. Caution: only 13 lowered genes are left, so that second test is weak. This check was added after seeing the results.

---

## Step 11: Streamlit app

### (a) What we are doing and why

A small interactive web page so that someone can explore the project in two minutes without reading code. Four tabs: main result, proteins, risk score, limits.

### (b) The clinical meaning

A risk score turns several protein levels into one number. Ours is a **demonstration only**: it was never tested on new patients, and Step 5 showed that its probabilities are unreliable at a new hospital. So the app shows how a profile compares with the study's AD and control groups. It never says "you have AD" and shows no percentage risk.

### (c) Method choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| Panel: YWHAZ, YWHAG, ALDOA, SMOC1, SPP1 | Top six in Step 9 without YWHAE, which failed the checks | All 20 proteins, too many to enter |
| Logistic regression | Simple, transparent, and best in Steps 5 and 7 | XGBoost |
| Inputs in "SDs from the average control" | Raw mass-spec values differ between labs | Raw intensities, meaningless elsewhere |
| Relative score, not probability | Poor calibration in Step 5 | "78% chance of AD", false precision |
| Headline accuracy stays 0.85 | These five were chosen using everyone, so their own AUC is too optimistic: the very mistake we study | Quoting the panel's own AUC as the result |

### (d) How to read the app

Move the five sliders. The chart shows the score's position among the study's control and AD people. The bars show which proteins push it up or down.

### (e) Interview questions

**Q1. Could a doctor use this app?**

> No. It is a demonstration. It would need testing in new hospitals, proper calibration, an agreed lab test, and regulatory approval.

**Q2. Why no percentage risk?**

> In Step 5 the probabilities were wrong at new hospitals: one site was predicted 26% AD when the truth was 48%. Ranking people was reliable, percentages were not.

**Q3. Your panel has a higher AUC than 0.85. Why not report it?**

> Because I chose those proteins using all the people. Testing them on the same people is double-dipping. The honest estimate is for the whole procedure, 0.85.

---

### Step 11 results

Run from the project folder: `.\.venv\Scripts\python.exe -m streamlit run app/app.py`. The app reads only small committed files (`app/panel.json`, `app/proteins.csv`, `figures/`), so it works without downloading the data.

The same five proteins give three different AUCs, which is the whole project in one example:

| How it is tested | AUC | Why |
|---|---|---|
| On the people it was built from | 0.92 | The model has seen them: worthless as evidence |
| On held-out hospitals, but proteins chosen using everyone | 0.86 | Still slightly optimistic |
| Everything, including choosing 20 proteins, without the test hospital (Step 5) | **0.85** | The one to report |

(The last row is the Step 5 pipeline with 20 proteins, so it is not the identical panel. The 0.92 also scales each person against their own hospital's controls.)

---

## Step 12: README and write-up

### (a) What we are doing and why

Two documents. The **README** is the project's front page: a visitor should grasp the question and the answer in 30 seconds. The **2-page write-up** is a short report for someone who wants the methods and reasoning.

### (b) The clinical meaning

The message to state carefully: the proteins carry real information about AD (0.85 is far above chance), but the usual way of testing overstates it, and nothing here is ready for patients.

### (c) Choices and alternatives

| Choice | Why | Alternative rejected |
|---|---|---|
| Answer first, then methods | Busy readers stop early | Chronological story |
| Four figures only | Each supports one claim | All fifteen |
| Surprises and failed predictions included | Shows honest science | Only what worked |
| Limitations placed prominently | A reviewer will find them anyway | A footnote |
| Write-up as a PDF | Easy to attach to an application | Markdown only |

### (d) How to check the output

Every number must match the saved result files. The write-up must fit on two pages.

### (e) Interview questions

**Q1. Tell me about this project in one minute.**

> I asked how much common pipeline mistakes inflate biomarker results. Using public spinal-fluid protein data for Alzheimer's, I built a naive pipeline and a rigorous one tested on unseen hospitals. The AUC fell from 0.92 to 0.85. No single mistake explained it; they compounded. I also found that a published three-protein panel holds up, but that one of its proteins alone does as well.

**Q2. What surprised you?**

> Two predictions failed. Choosing proteins on everyone, the textbook mistake, did not inflate my 20-protein panel. And training on two hospitals was no better than one. I checked both before reporting them.

**Q3. What would you do next?**

> Test the fixed panel on an independent cohort, include other dementias to check specificity, and recalibrate for each hospital.

---
