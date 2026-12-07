"""Step 8: re-test the ALDOA / LDHB / PKM panel of van Zalm et al. 2023.
Run:  python src/replication.py

That paper already validated the panel on these people, so this is a stricter re-test:
no young controls (Kiel), unseen hospitals, and a comparison with random panels.

Output: data/processed/replication.json, figures/08_replication.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.load_data import load
from src.models import logistic
from src.plotting import AXIS, BLUE, INK, INK_2, plt, save
from src.preprocess import ProteinCleaner
from src.rigorous import (SITES, boot_site, boot_weights, get_data, interval, pair_matrices,
                          site_aucs)

PANEL = ["ALDOA", "LDHB", "PKM|P14618"]  # main form of PKM, fixed in advance
PAPER = {"ALDOA": 0.81, "LDHB": 0.78, "PKM|P14618": 0.73, "Panel": 0.83}
TRIOS = 1000


def model():
    return make_pipeline(StandardScaler(), logistic())


def folds(raw, samples):
    """Cleaned (train, test, labels, test rows) for each held-out site."""
    site, y = samples["group"].to_numpy(), samples["ad"].to_numpy()
    out = []
    for s in SITES:
        test = site == s
        c = ProteinCleaner().fit(raw[~test])
        out.append((c.transform(raw[~test]), c.transform(raw[test]), y[~test], test))
    return out


def panel_scores(proteins, cleaned):
    score = np.zeros(sum(len(te) for _, te, _, _ in cleaned))
    for tr, te, y, test in cleaned:
        fitted = model().fit(tr[proteins].to_numpy(), y)
        score[test] = fitted.decision_function(te[proteins].to_numpy())
    return score


def mean_auc(score, samples):
    return float(np.mean(list(site_aucs(pair_matrices(score, samples)).values())))


def reproduce():
    """The paper's setup: all 197 people, intensities as published, one overall AUC."""
    raw, samples, _ = load()
    y, X = samples["ad"], np.log2(raw[PANEL])
    out = {p: roc_auc_score(y, X[p]) for p in PANEL}
    out["Panel"] = roc_auc_score(y, model().fit(X, y).decision_function(X))
    clean = ProteinCleaner().fit_transform(raw)[PANEL]
    cleaned = {p: roc_auc_score(y, clean[p]) for p in PANEL}
    cleaned["Panel"] = roc_auc_score(y, model().fit(clean, y).decision_function(clean))
    return {"as_published": out, "our_cleaning": cleaned}


def plot(rows, trios, panel_auc):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.1, 1])
    for i, (name, r) in enumerate(rows.items()):
        color = BLUE if name.startswith("Published panel") else INK_2
        ax.plot(r["ci"], [-i, -i], color=color, lw=2, solid_capstyle="round")
        ax.scatter(r["auc"], -i, color=color, s=64, edgecolors="white", zorder=3)
        ax.annotate(f"{r['auc']:.2f}", (r["auc"], -i), xytext=(0, 8), ha="center",
                    textcoords="offset points", fontsize=9, color=INK)
    ax.axvline(0.5, color=AXIS, lw=1.2)
    ax.set_yticks([-i for i in range(len(rows))], list(rows))
    ax.grid(axis="y", visible=False)
    ax.set(title="Tested on unseen hospitals", xlabel="Mean AUC (line = 95% CI)",
           xlim=(0.48, 0.95), ylim=(-len(rows) + 0.5, 0.7))

    n, _, _ = ax2.hist(trios, bins=30, color="#b9b9b9", edgecolor="white", linewidth=0.8)
    ax2.axvline(panel_auc, color=BLUE, lw=2)
    ax2.set_ylim(0, n.max() * 1.22)
    ax2.annotate(f"Published panel\nbeats {100 * np.mean(trios < panel_auc):.0f}% of them",
                 (panel_auc, n.max() * 1.1), xytext=(-8, 0), textcoords="offset points",
                 ha="right", va="center", color=INK, fontsize=9.5)
    ax2.grid(axis="x", visible=False)
    ax2.set(title=f"{TRIOS:,} random trios of AD-related proteins",
            xlabel="Mean AUC on unseen hospitals", ylabel="Number of trios")
    fig.tight_layout(w_pad=3)
    save(fig, "08_replication.png")


def main():
    out = {"reproduction": reproduce(), "paper": PAPER}
    print("Paper's setup (197 people)")
    print(pd.DataFrame({"paper": PAPER, **out["reproduction"]}).round(3).to_string())

    raw, samples = get_data()
    y, weights, cleaned = samples["ad"].to_numpy(), boot_weights(samples), folds(raw, samples)
    everyone = ProteinCleaner().fit_transform(raw)
    print("\nSame, without Kiel (181), our cleaning:",
          {p: round(roc_auc_score(y, everyone[p]), 3) for p in PANEL}, "panel",
          round(roc_auc_score(y, model().fit(everyone[PANEL], y).decision_function(everyone[PANEL])), 3))

    step5 = pd.read_csv(DATA_PROCESSED / "loco_predictions.csv", index_col=0).loc[samples.index]
    scores = {
        "Top 20 + logistic (Step 5)": step5["Top 20 + logistic"].to_numpy(),
        "LASSO (Step 5)": step5["LASSO"].to_numpy(),
        "Published panel (3 proteins)": panel_scores(PANEL, cleaned),
        "ALDOA alone": panel_scores(PANEL[:1], cleaned),
        "LDHB alone": panel_scores(PANEL[1:2], cleaned),
        "PKM alone": panel_scores(PANEL[2:], cleaned),
        "Age and sex only": step5["Age and sex only"].to_numpy(),
    }
    rows, draws = {}, {}
    for name, score in scores.items():
        pairs = pair_matrices(score, samples)
        draws[name] = np.mean(list(boot_site(pairs, samples, weights).values()), axis=0)
        rows[name] = {"auc": mean_auc(score, samples), "ci": interval(draws[name]),
                      "sites": {s: float(v) for s, v in site_aucs(pairs).items()}}
    out["unseen_hospitals"] = rows
    print("\nUnseen hospitals")
    for name, r in rows.items():
        print(f"{name:32s} {r['auc']:.3f} {np.round(r['ci'], 3)} {({s: round(v, 2) for s, v in r['sites'].items()})}")
    panel = "Published panel (3 proteins)"
    out["panel_minus"] = {}
    for other in scores:
        if other != panel:
            d = rows[panel]["auc"] - rows[other]["auc"]
            ci = interval(draws[panel] - draws[other])
            out["panel_minus"][other] = {"diff": d, "ci": ci}
            print(f"  panel minus {other}: {d:+.3f} {np.round(ci, 3)}")
    other_form = [*PANEL[:2], "PKM|P14618-2"]
    print("With the other PKM form:", round(mean_auc(panel_scores(other_form, cleaned), samples), 3))
    for tr, _, labels, test in cleaned:
        coef = model().fit(tr[PANEL].to_numpy(), labels)[-1].coef_[0]
        print("  weights when holding out", samples["group"][test].iloc[0], dict(zip(PANEL, coef.round(2))))

    diff = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0)
    in_all = set.intersection(*[set(tr.columns) for tr, *_ in cleaned])
    significant = [p for p in diff.index[diff["fdr"] < 0.05] if p in in_all]
    pools = {"significant": significant, "significant_up": [p for p in significant if diff.loc[p, "log2fc"] > 0],
             "any": sorted(in_all)}
    rng = np.random.default_rng(SEED)
    out["random_trios"] = {}
    for pool, names in pools.items():
        picks = [list(rng.choice(names, 3, replace=False)) for _ in range(TRIOS)]
        aucs = np.array(Parallel(n_jobs=-2)(delayed(lambda p: mean_auc(panel_scores(p, cleaned), samples))(p)
                                            for p in picks))
        if pool == "significant":
            shown = aucs
        best = np.argsort(-aucs)[:5]
        out["random_trios"][pool] = {"n_pool": len(names), "median": float(np.median(aucs)),
                                     "p95": float(np.quantile(aucs, 0.95)), "max": float(aucs.max()),
                                     "panel_beats": float(np.mean(aucs < rows[panel]["auc"]))}
        print(pool, {k: round(v, 3) for k, v in out["random_trios"][pool].items()},
              [(picks[i], round(aucs[i], 3)) for i in best])

    (DATA_PROCESSED / "replication.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot(rows, shown, rows[panel]["auc"])


if __name__ == "__main__":
    main()
