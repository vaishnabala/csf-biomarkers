"""Step 6: stability selection. Run:  python src/stability.py

How often does LASSO choose each protein when the people are resampled 1,000 times?
Shuffled labels show how stable the *luckiest* useless protein looks.

Output: data/processed/stability.csv, stability_results.json, figures/06_stability.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.models import N_PROTEINS, lasso
from src.plotting import BLUE, INK, INK_2, plt, save
from src.preprocess import ProteinCleaner
from src.rigorous import get_data, within_site_z

BOOTSTRAPS = 1000
SHUFFLES, SHUFFLE_BOOTSTRAPS = 200, 100
FAMILY_R = 0.7  # proteins in one family all correlate at least this much
CUTS = (0.3, 0.5, 0.8)
SHOWN = 20
PANEL = ["ALDOA", "LDHB", "PKM"]  # the published panel tested in Step 8


def resample(site, y, rng):
    """Row numbers of a bootstrap drawn within each site x diagnosis group."""
    rows = []
    for s in np.unique(site):
        for d in (0, 1):
            here = np.where((site == s) & (y == d))[0]
            rows.append(rng.choice(here, len(here)))
    return np.concatenate(rows)


def coefs(X, y, site, C, n, seed):
    """LASSO coefficients (n x proteins) from n bootstraps, scaled within site each time."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, X.shape[1]))
    for b in range(n):
        rows = resample(site, y, rng)
        Z = X[rows].copy()
        for s in np.unique(site):
            here = site[rows] == s
            sd = Z[here].std(axis=0)
            Z[here] = (Z[here] - Z[here].mean(axis=0)) / np.where(sd == 0, 1, sd)
        out[b] = lasso(C).fit(Z, y[rows]).coef_[0]
    return out


def choose_c(X, labels, site, seed):
    """Penalty giving on average N_PROTEINS proteins per run (bisection on log C)."""
    lo, hi = np.log(0.005), np.log(1.0)
    for step in range(8):
        C = np.exp((lo + hi) / 2)
        size = np.mean([(coefs(X, y, site, C, 10, seed + i) != 0).sum(axis=1).mean()
                        for i, y in enumerate(labels)])
        lo, hi = (lo, np.log(C)) if size > N_PROTEINS else (np.log(C), hi)
    return float(C), float(size)


def families(clean, groups):
    """Cluster proteins so that every pair inside a family correlates above FAMILY_R."""
    R = np.corrcoef(within_site_z(clean, groups).to_numpy(), rowvar=False)
    D = np.clip(1 - R, 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "complete"), 1 - FAMILY_R, "distance")


def any_member(picked, family):
    """Share of runs in which at least one member of each family was chosen."""
    return pd.DataFrame(picked.T).groupby(family).any().mean(axis=1)


def null_max(X, y, site, C, family, seed):
    """One shuffle of the labels: highest frequencies, panel size, proteins above each cut-off."""
    picked = coefs(X, y, site, C, SHUFFLE_BOOTSTRAPS, seed) != 0
    frequency = picked.mean(axis=0)
    return (frequency.max(), any_member(picked, family).max(), picked.sum(axis=1).mean(),
            *[(frequency > cut).sum() for cut in CUTS])


def shuffled(y, site, rng):
    fake = y.copy()
    for s in np.unique(site):
        fake[site == s] = rng.permutation(y[site == s])
    return fake


def plot(table, chance):
    """Families are left out: their frequencies barely differ from single proteins."""
    t = table.head(SHOWN)
    pos = -np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    ax.barh(pos, 100 * t["frequency"], height=0.6, color=BLUE)
    ax.axvline(100 * chance, color=INK, lw=1.2)
    ax.annotate("Chance limit:\nwith shuffled labels,\nonly 5% of runs have\nany protein above this",
                (100 * chance, pos[-3]), xytext=(6, 0), textcoords="offset points", fontsize=9,
                color=INK_2, va="center")
    ax.set_yticks(pos, [p.split("|")[0] for p in t.index])
    ax.grid(axis="y", visible=False)
    ax.set(title=f"How often LASSO chose each protein in {BOOTSTRAPS:,} resamples",
           xlabel="Chosen in % of runs", xlim=(0, 103), ylim=(pos[-1] - 0.7, 0.7))
    fig.tight_layout()
    save(fig, "06_stability.png")


def main():
    raw, samples = get_data()
    clean = ProteinCleaner().fit_transform(raw)
    X, y, site = clean.to_numpy(), samples["ad"].to_numpy(), samples["group"].to_numpy()
    family = families(clean, samples["group"])
    rng = np.random.default_rng(SEED)
    parallel = Parallel(n_jobs=-2)

    C, _ = choose_c(X, [y] * 5, site, SEED)
    chunks = parallel(delayed(coefs)(X, y, site, C, 50, SEED + i) for i in range(BOOTSTRAPS // 50))
    B = np.vstack(chunks)
    picked = B != 0

    # The same panel size is imposed on shuffled labels, so the comparison is fair.
    fakes = [shuffled(y, site, rng) for _ in range(SHUFFLES)]
    C_null, _ = choose_c(X, fakes[:10], site, SEED)
    null = np.array(parallel(delayed(null_max)(X, f, site, C_null, family, SEED + 10_000 + i)
                             for i, f in enumerate(fakes)))
    chance, chance_family = np.quantile(null[:, :2], 0.95, axis=0)

    table = pd.DataFrame({"frequency": picked.mean(axis=0), "family": family}, index=clean.columns)
    table["up_share"] = (B > 0).sum(axis=0) / np.maximum(picked.sum(axis=0), 1)
    table["family_frequency"] = table["family"].map(any_member(picked, family))
    table["family_size"] = table.groupby("family")["family"].transform("size")
    diff = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0)
    table["diff_rank"] = diff["rank"].reindex(table.index)
    table = table.sort_values("frequency", ascending=False)
    table.rename_axis("protein").to_csv(DATA_PROCESSED / "stability.csv")

    halves = np.corrcoef(picked[::2].mean(axis=0), picked[1::2].mean(axis=0))[0, 1]
    out = {"C": C, "C_null": C_null, "panel_size": float(picked.sum(axis=1).mean()),
           "panel_size_range": [int(v) for v in np.quantile(picked.sum(axis=1), [0.025, 0.975])],
           "panel_size_null": float(null[:, 2].mean()),
           "chance_95": float(chance), "chance_median": float(np.median(null[:, 0])),
           "chance_family_95": float(chance_family),
           "over_cut": {str(c): {"real": int((table["frequency"] > c).sum()),
                                 "shuffled_mean": float(null[:, 3 + i].mean())}
                        for i, c in enumerate(CUTS)},
           "over_chance": int((table["frequency"] > chance).sum()),
           "ever_chosen": int((table["frequency"] > 0).sum()), "n_proteins": len(table),
           "halves_agreement": float(halves)}
    (DATA_PROCESSED / "stability_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(table.head(25).round(2).to_string())

    print("\nFamilies (2+ members) above the family chance level")
    multi = table[(table["family_size"] > 1) & (table["family_frequency"] > chance_family)]
    for f, g in multi.groupby("family", sort=False):
        print(f"{g['family_frequency'].iloc[0]:.2f}", g["frequency"].round(2).head(10).to_dict(),
              f"({len(g)} members)")
    print("\nPublished panel and 14-3-3 proteins")
    wanted = [p for p in table.index if p.split("|")[0] in PANEL or p.startswith("YWHA")]
    print(table.loc[wanted].round(2).to_string())
    R = within_site_z(clean, samples["group"])[[*wanted, "GOT2", "SPP1|P10451-5", "SMOC1"]].corr()
    print("\nCorrelations within site")
    print(R.round(2).to_string())
    print("Top 6 exact:", table["frequency"].head(6).to_dict())
    print("Family sizes:", table.drop_duplicates("family")["family_size"].value_counts().to_dict())
    plot(table, chance)


if __name__ == "__main__":
    main()
