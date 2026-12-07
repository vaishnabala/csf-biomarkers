"""Step 4: the NAIVE pipeline, wrong on purpose. Run:  python src/naive.py

Mistakes: cleaning, scaling and protein selection on everyone; random CV that mixes sites;
tau (MAPT) kept although it defines the label; Kiel's young controls kept.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.load_data import load
from src.models import MODELS, N_PROTEINS, logistic, selecting, top_proteins
from src.plotting import AXIS, BLUE, INK, INK_2, plt, save
from src.preprocess import ProteinCleaner

REPEATS, SHUFFLES = 20, 500


def random_cv(make_model, X, y, seed):
    """Random stratified 5-fold CV. Returns (mean fold AUC, out-of-fold probabilities)."""
    probability, aucs = np.zeros(len(y)), []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        probability[test] = make_model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], probability[test]))
    return np.mean(aucs), probability


def leaky_selection(X, y):
    """The key mistake: choose proteins using everyone, including future test people."""
    return top_proteins().fit(X, y)


def main():
    raw, samples, _ = load()
    y = samples["ad"].to_numpy()
    clean = ProteinCleaner().fit_transform(raw)
    X = StandardScaler().fit_transform(clean.to_numpy())
    selector = leaky_selection(X, y)
    chosen = list(clean.columns[selector.get_support()])
    print(f"{X.shape[0]} people x {X.shape[1]} proteins; selected {len(chosen)}: {chosen}")

    Xs = selector.transform(X)
    results, curves, grid = {}, {}, np.linspace(0, 1, 201)
    for name, make_model in MODELS.items():
        runs = [random_cv(make_model, Xs, y, SEED + r) for r in range(REPEATS)]
        aucs = np.array([a for a, _ in runs])
        tprs = []
        for _, p in runs:
            fpr, tpr, _ = roc_curve(y, p)
            tprs.append(np.interp(grid, fpr, tpr))
        curves[name] = np.r_[0, np.mean(tprs, axis=0)]
        calls = np.array([p > 0.5 for _, p in runs])
        results[name] = {
            "auc": aucs.mean(), "auc_min": aucs.min(), "auc_max": aucs.max(),
            "accuracy": (calls == y).mean(), "sensitivity": calls[:, y == 1].mean(),
            "specificity": (~calls[:, y == 0]).mean(),
        }
    print(pd.DataFrame(results).T.round(3).to_string())

    # Shuffled labels: there is nothing to find, so an honest pipeline must score about 0.5.
    rng = np.random.default_rng(SEED)
    leaky, honest = [], []
    for i in range(SHUFFLES):
        fake = rng.permutation(y)
        leaky.append(random_cv(logistic, leaky_selection(X, fake).transform(X), fake, i)[0])
        honest.append(random_cv(lambda: selecting(logistic()), X, fake, i)[0])
    null = {"select_outside": np.array(leaky), "select_inside": np.array(honest)}
    for k, v in null.items():
        results[f"shuffled_{k}"] = {"auc": v.mean(), "p2.5": np.quantile(v, 0.025),
                                    "p97.5": np.quantile(v, 0.975)}
        print(k, {a: round(float(b), 3) for a, b in results[f"shuffled_{k}"].items()})

    out = {k: {a: round(float(b), 4) for a, b in v.items()} for k, v in results.items()}
    out["proteins"] = chosen
    (DATA_PROCESSED / "naive_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for (name, curve), color in zip(curves.items(), (BLUE, INK)):
        left.plot(np.r_[0, grid], curve, color=color, lw=2,
                  label=f"{name}: AUC {results[name]['auc']:.2f}")
    left.plot([0, 1], [0, 1], color=AXIS, lw=1.2)
    left.annotate("coin flip", (0.62, 0.62), xytext=(8, -12), textcoords="offset points",
                  color=INK_2, fontsize=9)
    left.set(title="Naive pipeline, real labels", xlabel="False positive rate",
             ylabel="True positive rate", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    left.legend(loc="lower right")

    bins = np.arange(0.2, 1.0, 0.02)
    right.hist(honest, bins, color=AXIS, ec="white", lw=1,
               label=f"Proteins chosen inside CV: mean {np.mean(honest):.2f}")
    right.hist(leaky, bins, color=BLUE, ec="white", lw=1, alpha=0.85,
               label=f"Proteins chosen on everyone: mean {np.mean(leaky):.2f}")
    right.axvline(0.5, color=INK, lw=1.2)
    right.set(title=f"Shuffled labels: nothing to find ({SHUFFLES} runs)", xlabel="AUC",
              ylabel="Number of runs", xlim=(0.25, 0.95))
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncols=1)
    fig.tight_layout(w_pad=3)
    save(fig, "04_naive.png")


if __name__ == "__main__":
    main()
