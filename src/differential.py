"""Step 3: differential abundance. Run:  python src/differential.py

One linear model per protein: log2 level ~ diagnosis + site + age + sex, observed values only.
Output: data/processed/differential.csv and figures/03_volcano.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adjustText import adjust_text
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.plotting import AXIS, DX_COLOR, INK, INK_2, plt, save
from src.preprocess import ProteinCleaner
from src.qc import SITES, load_main

FDR = 0.05
POSITIVE_CONTROLS = ["MAPT", "SOD1", "PARK7"]
PUBLISHED_PANEL = ["ALDOA", "LDHB", "PKM|P14618", "PKM|P14618-2"]


def covariates(samples: pd.DataFrame, site: bool = True) -> pd.DataFrame:
    """Age (centred, per 10 years), sex and, optionally, site indicators."""
    C = pd.DataFrame({"age": (samples["age"] - samples["age"].mean()) / 10,
                      "female": (samples["sex"] == "f").astype(float)})
    if site:
        C = C.join(pd.get_dummies(samples["site"], drop_first=True).astype(float))
    return C


def fit_all(Y: pd.DataFrame, ad: pd.Series, C: pd.DataFrame) -> pd.DataFrame:
    """Least squares per protein. Returns the diagnosis effect, SE, p, FDR and n."""
    D = np.column_stack([ad.to_numpy(float), np.ones(len(C)), C.to_numpy(float)])
    rows = []
    for values in Y.to_numpy().T:
        seen = ~np.isnan(values)
        d, y = D[seen], values[seen]
        inverse = np.linalg.pinv(d.T @ d)
        beta = inverse @ d.T @ y
        df = len(y) - d.shape[1]
        variance = ((y - d @ beta) ** 2).sum() / df
        se = np.sqrt(variance * inverse[0, 0])
        rows.append((beta[0], se, 2 * stats.t.sf(abs(beta[0] / se), df), beta[0] / np.sqrt(variance),
                     len(y)))
    out = pd.DataFrame(rows, index=Y.columns, columns=["log2fc", "se", "p", "effect_sd", "n"])
    out["fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    return out


def plot_volcano(res: pd.DataFrame) -> None:
    y = -np.log10(res["p"])
    hit = res["fdr"] < FDR
    groups = (("Not significant", ~hit, AXIS), ("Higher in AD", hit & (res["log2fc"] > 0), DX_COLOR["AD"]),
              ("Lower in AD", hit & (res["log2fc"] < 0), DX_COLOR["Control"]))
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, mask, color in groups:
        ax.scatter(res.loc[mask, "log2fc"], y[mask], s=30, color=color, edgecolors="white",
                   linewidths=0.6, alpha=0.9, label=f"{name} ({mask.sum()})")
    if hit.any():
        line = y[hit].min()
        ax.axhline(line, color=AXIS, lw=1.2)
        ax.annotate("5% FDR", (1, line), xycoords=("axes fraction", "data"), ha="right",
                    xytext=(0, 4), textcoords="offset points", color=INK_2, fontsize=9)
    ranked = res.sort_values("p")
    named = set(POSITIVE_CONTROLS) | set(PUBLISHED_PANEL) | set(ranked.index[:8])
    named |= set(ranked[ranked["log2fc"] < 0].index[:5])
    texts = []
    for p in sorted(named & set(res.index)):
        label = {"PKM|P14618": "PKM", "PKM|P14618-2": "PKM (isoform 2)"}.get(p, p.split("|")[0])
        texts.append(ax.text(res.loc[p, "log2fc"], y[p], label, fontsize=9, color=INK,
                             fontweight="bold" if p in POSITIVE_CONTROLS else "normal"))
    adjust_text(texts, ax=ax, x=res["log2fc"].to_numpy(), y=y.to_numpy(),
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7})
    ax.set(title="Protein differences, AD vs control (adjusted for site, age, sex)",
           xlabel="log2 fold change (right = higher in AD)", ylabel="Strength of evidence (-log10 p)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.11), ncols=3, handletextpad=0.1)
    fig.tight_layout()
    save(fig, "03_volcano.png")


def main():
    raw, samples = load_main()
    qc = pd.read_csv(DATA_PROCESSED / "sample_info_qc.csv", index_col="run").loc[samples.index]
    Y = ProteinCleaner(impute=False).fit(raw).transform(raw)
    ad, C = samples["ad"], covariates(samples)

    res = fit_all(Y, ad, C)
    res["rank"] = res["p"].rank().astype(int)
    for site in SITES:
        m = samples["site"] == site
        res[f"log2fc_{site}"] = fit_all(Y[m], ad[m], covariates(samples[m], site=False))["log2fc"]
    signs = np.sign(res[[f"log2fc_{s}" for s in SITES]])
    res["same_direction"] = signs.eq(signs.iloc[:, 0], axis=0).all(axis=1)
    res.sort_values("p").to_csv(DATA_PROCESSED / "differential.csv")

    hit = res["fdr"] < FDR
    print(f"Tested {len(res)}; FDR<5%: {hit.sum()} (higher {(hit & (res.log2fc > 0)).sum()}, "
          f"lower {(hit & (res.log2fc < 0)).sum()}); same direction in all 3 sites: "
          f"{res.loc[hit, 'same_direction'].mean():.0%} of hits vs {res.loc[~hit, 'same_direction'].mean():.0%} of the rest")
    show = ["rank", "log2fc", "p", "fdr", "effect_sd", "n", "same_direction"]
    print(res.loc[POSITIVE_CONTROLS + PUBLISHED_PANEL, show].to_string())
    print("\nTop 20\n", res.sort_values("p").head(20)[show].to_string())

    flagged = qc["blood_flag"].astype(bool)
    variants = {
        "no adjustment": fit_all(Y, ad, C[[]]),
        "site only": fit_all(Y, ad, C.drop(columns=["age", "female"])),
        "without 19 bloody samples": fit_all(Y[~flagged], ad[~flagged], covariates(samples[~flagged])),
        "also adjust brain-plasma axis": fit_all(Y, ad, C.assign(axis=qc["brain_plasma"])),
    }
    print("\nSensitivity")
    for name, v in variants.items():
        vhit = v["fdr"] < FDR
        print(f"{name:32s} hits {vhit.sum():4d}; shared with main {(vhit & hit).sum():4d}; "
              f"log2fc corr {v['log2fc'].corr(res['log2fc']):.2f}; ranks "
              + str({p: int(v['p'].rank()[p]) for p in POSITIVE_CONTROLS})
              + f"; median log2fc {v['log2fc'].median():+.3f}")

    rng = np.random.default_rng(SEED)
    counts = []
    for _ in range(100):
        shuffled = ad.groupby(samples["site"]).transform(lambda s: rng.permutation(s.to_numpy()))
        counts.append(int((fit_all(Y, shuffled, C)["fdr"] < FDR).sum()))
    counts = np.array(counts)
    print(f"\n100 label shuffles within site: median hits {np.median(counts):.0f}, "
          f"95th pct {np.quantile(counts, .95):.0f}, max {counts.max()}, share with >0: {(counts > 0).mean():.0%}")
    plot_volcano(res)


if __name__ == "__main__":
    main()
