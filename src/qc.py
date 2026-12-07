"""Step 2: quality control. Run:  python src/qc.py  (after src/load_data.py)

Kiel is left out: all 16 are controls, median age 32, with no tau or amyloid test.
The cleaned table is for exploration. Models re-fit the cleaning inside each fold.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.load_data import load
from src.plotting import (AXIS, BLUE, DOT, DX_COLOR, DX_MARKER, INK, INK_2, SITE_COLOR,
                          SITE_MARKER, plt, save)
from src.preprocess import ProteinCleaner

SITES = list(SITE_COLOR)
BLOOD_TOP = 0.10  # flag this share of people, those with the most haemoglobin


def load_main():
    """Raw matrix and sample table for the main analysis (without Kiel)."""
    X, samples, _ = load()
    keep = samples["site"] != "Kiel"
    samples = samples[keep].copy()
    samples["dx"] = samples["ad"].map({0: "Control", 1: "AD"})
    return X[keep], samples


def blood_level(raw: pd.DataFrame) -> pd.Series:
    """log2 haemoglobin (HBA1 + HBB); NaN = none detected.

    Absolute, not relative to site: a within-site score would hide a site whose samples
    are bloody overall.
    """
    total = raw[["HBA1", "HBB"]].fillna(0).sum(axis=1)
    return np.log2(total.where(total > 0))


def brain_plasma_axis(Z: pd.DataFrame, site: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Main pattern of variation within sites: (score per person, weight per protein).

    Oriented so that a high score means less albumin, a protein that comes from blood plasma.
    """
    within = Z - Z.groupby(site).transform("mean")
    pca = PCA(n_components=1, random_state=SEED)
    score = pd.Series(pca.fit_transform(within)[:, 0], index=Z.index)
    weight = pd.Series(pca.components_[0], index=Z.columns)
    sign = -np.sign(weight["ALB"])
    return sign * score / score.std(), sign * weight


def variance_explained(Z: pd.DataFrame, design: pd.DataFrame) -> float:
    """Mean R^2 across standardised proteins for one factor."""
    D = np.column_stack([np.ones(len(design)), design.to_numpy(float)])
    fitted = D @ np.linalg.lstsq(D, Z.to_numpy(), rcond=None)[0]
    return float((fitted.var(axis=0) / Z.to_numpy().var(axis=0)).mean())


def plot_missingness(raw, samples):
    abundance, missing = np.log2(raw).median(), raw.isna().mean() * 100
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))

    left.scatter(abundance, missing, s=16, color=BLUE, alpha=0.35, linewidths=0)
    bins = pd.qcut(abundance, 12)
    trend = pd.DataFrame({"x": abundance, "y": missing}).groupby(bins, observed=True).median()
    left.plot(trend["x"], trend["y"], color=INK, lw=2)
    left.annotate("median", trend.iloc[1], xytext=(8, 6), textcoords="offset points", color=INK)
    left.axhline(30, color=AXIS, lw=1.2)
    left.annotate("30% filter: proteins above are dropped", (abundance.max(), 30), ha="right",
                  xytext=(0, 4), textcoords="offset points", color=INK_2, fontsize=9)
    left.set(title="Scarce proteins are missing more often", ylim=(-3, 103),
             xlabel="Protein abundance (median log2 intensity)", ylabel="Missing (% of people)")

    rng = np.random.default_rng(SEED)
    per_person = raw.isna().mean(axis=1) * 100
    for i, site in enumerate(SITES):
        v = per_person[samples["site"] == site]
        right.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, color=SITE_COLOR[site],
                      marker=SITE_MARKER[site], **DOT)
        right.hlines(v.median(), i - 0.3, i + 0.3, color=INK, lw=2, zorder=3)
    right.set_xticks(range(3), SITES)
    right.grid(axis="x", visible=False)
    right.set(title="Missing values per person (line = median)", xlim=(-0.6, 2.6),
              ylabel="Missing (% of proteins)")
    right.set_ylim(bottom=0)
    fig.tight_layout(w_pad=3)
    save(fig, "02_missingness.png")


def plot_pca(scores, ratio, samples):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    order = np.random.default_rng(SEED).permutation(len(scores))  # no group always on top
    panels = (("Coloured by site", "site", SITE_COLOR, SITE_MARKER),
              ("Same people, coloured by diagnosis", "dx", DX_COLOR, DX_MARKER))
    for ax, (title, column, colors, markers) in zip(axes, panels):
        for k in order:
            g = samples[column].iloc[k]
            ax.scatter(scores[k, 0], scores[k, 1], color=colors[g], marker=markers[g], **DOT)
        for g in colors:
            ax.scatter([], [], color=colors[g], marker=markers[g], **DOT,
                       label=f"{g} (n={(samples[column] == g).sum()})")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=3, handletextpad=0.1)
        ax.set(title=title, xlabel=f"PC1 ({ratio[0]:.0%} of variation)")
    axes[0].set_ylabel(f"PC2 ({ratio[1]:.0%} of variation)")
    fig.tight_layout(w_pad=3)
    save(fig, "02_pca.png")


def plot_blood(samples):
    rng = np.random.default_rng(SEED)
    floor = samples["blood"].min() - 1.5  # where people with no detected haemoglobin are drawn
    cutoff = samples.loc[samples["blood_flag"], "blood"].min()
    shown = samples["blood"].fillna(floor)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, site in enumerate(SITES):
        for j, dx in enumerate(DX_COLOR):
            v = shown[(samples["site"] == site) & (samples["dx"] == dx)]
            x = i + (j - 0.5) * 0.4
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(v)), v, color=DX_COLOR[dx],
                       marker=DX_MARKER[dx], label=dx if i == 0 else None, **DOT)
            ax.hlines(v.median(), x - 0.16, x + 0.16, color=INK, lw=2, zorder=3)
    ax.axhline(cutoff, color=AXIS, lw=1.2)
    ax.annotate("flagged: highest 10%", (2.58, cutoff), ha="right", xytext=(0, 4),
                textcoords="offset points", color=INK_2, fontsize=9)
    ticks = [14, 16, 18, 20, 22, 24, 26]
    ax.set_yticks([floor, *ticks], ["none\ndetected", *ticks])
    ax.set_xticks(range(3), SITES)
    ax.grid(axis="x", visible=False)
    ax.set(title="Blood contamination by site and diagnosis (line = median)", xlim=(-0.6, 2.6),
           ylabel="Haemoglobin (log2 intensity)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncols=2, handletextpad=0.1)
    fig.tight_layout()
    save(fig, "02_blood.png")


def main():
    raw, samples = load_main()
    missing = raw.isna().mean()
    cleaner = ProteinCleaner().fit(raw)
    clean = cleaner.transform(raw)
    print(f"People {len(raw)} (AD {samples['ad'].sum()}); proteins {raw.shape[1]} -> {clean.shape[1]}"
          f" after the 30% filter; reference proteins {len(cleaner.reference_)}")
    print(f"Values imputed in kept proteins: {raw[clean.columns].isna().mean().mean():.1%}")
    rho = np.log2(raw).median().corr(missing, method="spearman")
    print(f"Abundance vs missingness: Spearman {rho:.2f}")
    per_person = raw.isna().mean(axis=1)
    print("Missing per person by site and diagnosis (median):")
    print(per_person.groupby([samples["site"], samples["dx"]]).median().unstack().round(3))
    print(f"Highest missing in one person: {per_person.max():.1%}")
    print("Missing in key proteins:")
    key = [p for p in raw.columns
           if p.split("|")[0] in {"MAPT", "SOD1", "PARK7", "HBA1", "HBB", "ALDOA", "LDHB", "PKM"}]
    print((missing[key] * 100).round(1).to_dict())
    print("Instrument/date prefix by site:")
    print(pd.crosstab(samples.index.str.extract(r"^(\d{8}_QX\d)")[0].values, samples["site"].values))

    Z = (clean - clean.mean()) / clean.std(ddof=0)
    pca = PCA(n_components=10, random_state=SEED)
    scores = pca.fit_transform(Z)

    samples["blood"] = blood_level(raw)
    ranked = samples["blood"].fillna(-np.inf)
    samples["blood_flag"] = ranked.rank(pct=True, method="max") > 1 - BLOOD_TOP
    factors = {
        "site": pd.get_dummies(samples["site"], drop_first=True),
        "diagnosis": samples[["ad"]],
        "age": samples[["age"]],
        "sex": (samples[["sex"]] == "f"),
        "blood": samples[["blood"]].fillna(samples["blood"].min()),
    }
    print("\nShare of total protein variation explained (chance: site 1.1%, others 0.6%)")
    print({k: f"{variance_explained(Z, v):.1%}" for k, v in factors.items()})
    Zs = Z.groupby(samples["site"]).transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    Zs = Zs.dropna(axis=1)
    print("After z-scoring within site, diagnosis explains "
          f"{variance_explained(Zs, factors['diagnosis']):.1%}")
    print("R2 of each PC with each factor:")
    print(pd.DataFrame({k: [variance_explained(pd.DataFrame(scores[:, [i]]), v) for i in range(5)]
                        for k, v in factors.items()}, index=[f"PC{i + 1}" for i in range(5)]).round(2))

    print(f"\nBlood-flagged: {samples['blood_flag'].sum()} "
          f"(no haemoglobin detected: {samples['blood'].isna().sum()})")
    print(samples.groupby(["site", "dx"])["blood_flag"].agg(["sum", "count"]).T)
    print("Median log2 haemoglobin by site:", samples.groupby("site")["blood"].median().round(1).to_dict())
    fit = smf.ols("blood ~ ad + C(site)", samples).fit()
    low, high = fit.conf_int().loc["ad"]
    print(f"Haemoglobin, AD - control (log2, site-adjusted): {fit.params['ad']:.2f} "
          f"(95% CI {low:.2f} to {high:.2f}), p={fit.pvalues['ad']:.2f}")
    within = clean.sub(clean.groupby(samples["site"]).transform("median"))
    print("Within-site Spearman with haemoglobin:",
          {p: round(float(within[p].corr(samples["blood"], method="spearman")), 2)
           for p in ["SOD1", "PARK7", "MAPT", "ALDOA", "LDHB", "PKM|P14618"]})
    print("Score checks: HBA1 vs HBB, HBA1 vs CA1 (within site)")
    logged = np.log2(raw[["HBA1", "HBB", "CA1"]])
    print(logged.sub(logged.groupby(samples["site"]).transform("median"))
          .corr(method="spearman").loc["HBA1"].round(2).to_dict())

    score, weight = brain_plasma_axis(Z, samples["site"])
    samples["brain_plasma"] = score
    order = weight.sort_values()
    print("\nMain within-site pattern. One end:", list(order.index[:8]), "other end:", list(order.index[-8:]))
    fit = smf.ols("brain_plasma ~ ad + age + C(sex) + C(site)", samples).fit()
    print(f"AD - control on that pattern: {fit.params['ad']:.2f} SD, p={fit.pvalues['ad']:.1e}")

    clean.to_csv(DATA_PROCESSED / "clean_matrix.csv")
    samples.to_csv(DATA_PROCESSED / "sample_info_qc.csv")
    plot_missingness(raw, samples)
    plot_pca(scores, pca.explained_variance_ratio_, samples)
    plot_blood(samples)


if __name__ == "__main__":
    main()
