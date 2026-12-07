"""Step 9: rank candidate biomarkers with TOPSIS. Run:  python src/topsis.py

Output: data/processed/topsis.csv, topsis_results.json, figures/09_topsis.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.plotting import BLUE, INK, plt, save
from src.rigorous import SITES

CRITERIA = {"effect": "Effect size", "fdr": "FDR", "agreement": "Hospital agreement",
            "shap": "SHAP", "selection": "Selection frequency"}
WEIGHTINGS, TOP, SHOWN = 1000, 10, 15


def criteria_table():
    """One row per significant protein; every criterion is 'higher is better'."""
    diff = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0)
    shap = pd.read_csv(DATA_PROCESSED / "shap_values.csv", index_col=0)
    stability = pd.read_csv(DATA_PROCESSED / "stability.csv", index_col=0)
    d = diff[(diff["fdr"] < 0.05) & (diff.index != "MAPT")]
    sd = d["log2fc"] / d["effect_sd"]
    by_site = d[[f"log2fc_{s}" for s in SITES]].mul(np.sign(d["log2fc"]), axis=0).div(sd.abs(), axis=0)
    return pd.DataFrame({
        "effect": d["effect_sd"].abs(),
        "fdr": -np.log10(d["fdr"]),
        # The weakest hospital, counted as 0 if its effect goes the other way.
        "agreement": by_site.min(axis=1).clip(lower=0),
        "shap": shap.abs().mean().reindex(d.index).fillna(0),
        "selection": stability["frequency"].reindex(d.index).fillna(0),
    }), np.sign(d["log2fc"])


def topsis(X, w):
    """Closeness to the ideal: 1 = best on every criterion, 0 = worst on every criterion."""
    V = X / np.sqrt((X**2).sum(axis=0)) * (w / w.sum())
    best = np.sqrt(((V - V.max(axis=0)) ** 2).sum(axis=1))
    worst = np.sqrt(((V - V.min(axis=0)) ** 2).sum(axis=1))
    return worst / (best + worst)


def rank(score):
    return pd.Series(-score).rank(method="min").astype(int).to_numpy()


def plot(t):
    t = t.head(SHOWN)
    pos = -np.arange(len(t))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for a, values, fmt in ((ax, t["score"], "{:.2f}"), (ax2, t["top10_share"] * 100, "{:.0f}%")):
        a.barh(pos, values, height=0.6, color=BLUE)
        for y, v in zip(pos, values):
            a.annotate(fmt.format(v), (v, y), xytext=(5, 0), textcoords="offset points",
                       va="center", fontsize=9, color=INK)
        a.grid(axis="y", visible=False)
    ax.set_yticks(pos, [p.split("|")[0] for p in t.index])
    ax.set(title="TOPSIS score (equal weights)", xlabel="1 = best on every criterion", xlim=(0, 1))
    ax2.set(title=f"In the top {TOP} under {WEIGHTINGS:,} random weightings", xlabel="% of weightings",
            xlim=(0, 112), xticks=range(0, 101, 20))
    fig.tight_layout(w_pad=3)
    save(fig, "09_topsis.png")


def main():
    C, sign = criteria_table()
    X = C.to_numpy()
    k = X.shape[1]
    t = C.assign(score=topsis(X, np.ones(k)), up_in_ad=sign > 0)
    t["rank"] = rank(t["score"].to_numpy())

    rng = np.random.default_rng(SEED)
    R = np.array([rank(topsis(X, w)) for w in rng.dirichlet(np.ones(k), WEIGHTINGS)])
    t["top10_share"] = (R <= TOP).mean(axis=0)
    t["rank_p5"], t["rank_p95"] = np.quantile(R, [0.05, 0.95], axis=0)

    # Robustness: drop one criterion; or use other ways of scaling and averaging.
    alternatives = {f"without {name}": rank(topsis(np.delete(X, i, 1), np.ones(k - 1)))
                    for i, name in enumerate(CRITERIA.values())}
    minmax = (X - X.min(axis=0)) / np.ptp(X, axis=0)
    alternatives["0-1 scaling"] = rank(topsis(minmax, np.ones(k)))
    alternatives["average of ranks"] = rank(C.rank().mean(axis=1).to_numpy())
    A = pd.DataFrame(alternatives, index=t.index)
    order = t.sort_values("rank").index
    t, A = t.loc[order], A.loc[order]
    t["worst_alternative"] = A.max(axis=1)
    t.rename_axis("protein").to_csv(DATA_PROCESSED / "topsis.csv")

    main_top = set(order[:TOP])
    overlap = {name: len(main_top & set(A.index[A[name] <= TOP])) for name in A}
    out = {"n": len(t), "top10_overlap": overlap,
           "score_top": t["score"].head(SHOWN).round(3).to_dict(),
           "always_top10": t.index[t["top10_share"] >= 0.95].tolist()}
    (DATA_PROCESSED / "topsis_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(t.head(20).round(3).to_string())
    print("\nCorrelations between criteria (Spearman)")
    print(C.corr("spearman").round(2).to_string())
    print("\nRanks under the alternatives")
    print(A.head(SHOWN).to_string())
    print("\nOthers:", t.loc[[p for p in t.index if p.split("|")[0] in ("LDHB", "PKM", "YWHAE", "MB", "ENO1")],
                             ["score", "rank", "top10_share", *CRITERIA]].round(3).to_string())
    plot(t)


if __name__ == "__main__":
    main()
