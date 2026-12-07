"""Step 7: would more people, or more hospitals, help? Run:  python src/learning_curve.py

Every model is tested on a hospital it never saw (same measure as Step 5).

Output: data/processed/learning_curve.json, figures/07_learning_curve.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.models import logistic, selecting, xgboost
from src.plotting import INK, SITE_COLOR, SITE_MARKER, plt, save
from src.preprocess import ProteinCleaner
from src.rigorous import SITES, boot_site, boot_weights, get_data, interval, pair_matrices, site_aucs, within_site_z

SIZES = [20, 30, 40, 60, 80, 98]  # 98 = everyone available when Berlin is held out
REPEATS = 100
MODELS = {"Top 20 + logistic": lambda: selecting(logistic()), "XGBoost": xgboost}
STYLE = {"Top 20 + logistic": (INK, "o"), "XGBoost": ("#8c8c8c", "s")}


def allocate(counts, n):
    """Split n people over the groups in proportion to their size (largest remainder)."""
    share = n * counts / counts.sum()
    take = np.floor(share).astype(int)
    order = np.argsort(-(share - take).to_numpy(), kind="stable")[: n - take.sum()]
    take.iloc[order] += 1
    return take


def draw(strata, take, rng):
    return np.concatenate([rng.choice(np.where(strata == g)[0], k, replace=False)
                           for g, k in take.items()])


def fit_score(raw, y, train, test, names, site=None):
    """Log-odds score of the test people from each model; cleaning uses training people only.

    With `site`, every hospital's proteins are put on its own scale (no labels needed).
    """
    c = ProteinCleaner().fit(raw.iloc[train])
    tr, te = c.transform(raw.iloc[train]), c.transform(raw.iloc[test])
    if site is not None:
        tr, te = within_site_z(tr, site[train]), within_site_z(te, site[test])
    tr, te = tr.to_numpy(), te.to_numpy()
    out = []
    for name in names:
        model = MODELS[name]().fit(tr, y[train])
        out.append(model.predict(te, output_margin=True) if name == "XGBoost"
                   else model.decision_function(te))
    return out


def one_subset(raw, samples, n, seed):
    """Scores (models x people): each site predicted from n people at the other two."""
    rng = np.random.default_rng([SEED, n, seed])
    y, site = samples["ad"].to_numpy(), samples["group"].to_numpy()
    strata = (samples["group"] + samples["ad"].astype(str)).to_numpy()
    scores = np.zeros((len(MODELS), len(y)))
    for s in SITES:
        counts = pd.Series(strata[site != s]).value_counts().sort_index()
        train = draw(strata, allocate(counts, n), rng)
        test = np.where(site == s)[0]
        scores[:, test] = fit_score(raw, y, train, test, MODELS)
    return scores


def one_vs_two(raw, samples, held_out, k, own_scale, seed):
    """Train on 2k people (k AD, k control): all from one site, or half from each of two."""
    rng = np.random.default_rng([SEED, k, seed, SITES.index(held_out)])
    y, site = samples["ad"].to_numpy(), samples["group"].to_numpy()
    strata = (samples["group"] + samples["ad"].astype(str)).to_numpy()
    test = np.where(site == held_out)[0]
    a, b = [s for s in SITES if s != held_out]
    plans = {a: {f"{a}0": k, f"{a}1": k}, b: {f"{b}0": k, f"{b}1": k},
             "two": {f"{s}{d}": k // 2 for s in (a, b) for d in (0, 1)}}
    out = {}
    for name, take in plans.items():
        score = np.zeros(len(y))
        score[test] = fit_score(raw, y, draw(strata, take, rng), test, ["Top 20 + logistic"],
                                site if own_scale else None)[0]
        out[name] = score
    return out


def plot(curve, per_site):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    for name, rows in curve.items():
        color, marker = STYLE[name]
        x = [r["n"] for r in rows]
        ax.fill_between(x, [r["p10"] for r in rows], [r["p90"] for r in rows], color=color,
                        alpha=0.13, lw=0)
        ax.plot(x, [r["auc"] for r in rows], color=color, lw=2, marker=marker, ms=8, mec="white",
                label=name)
    ax.set(title="Mean of 3 unseen hospitals", ylabel="AUC on people from an unseen hospital")
    ax.legend(loc="lower right")
    for s in SITES:
        ax2.plot(SIZES, per_site[s], color=SITE_COLOR[s], lw=2, marker=SITE_MARKER[s], ms=8,
                 mec="white", label=f"Tested on {s}")
    ax2.set(title="Top 20 + logistic, by hospital")
    ax2.legend(loc="lower right")
    for a in (ax, ax2):
        a.set(xlabel="Number of people used for training", xlim=(16, 102), xticks=SIZES)
    ax.set_ylim(0.55, 0.96)
    fig.tight_layout(w_pad=2)
    save(fig, "07_learning_curve.png")


def main():
    raw, samples = get_data()
    weights = boot_weights(samples)
    parallel = Parallel(n_jobs=-2)
    out = {"curve": {m: [] for m in MODELS}, "per_site": {m: {s: [] for s in SITES} for m in MODELS}}
    draws = {m: {} for m in MODELS}

    for n in SIZES:
        P = np.array(parallel(delayed(one_subset)(raw, samples, n, i) for i in range(REPEATS)))
        for j, name in enumerate(MODELS):
            each = [np.mean(list(site_aucs(pair_matrices(p, samples)).values())) for p in P[:, j]]
            pairs = pair_matrices(P[:, j], samples)
            point = site_aucs(pairs)
            draws[name][n] = np.mean(list(boot_site(pairs, samples, weights).values()), axis=0)
            out["curve"][name].append({"n": n, "auc": float(np.mean(list(point.values()))),
                                       "p10": float(np.quantile(each, 0.1)),
                                       "p90": float(np.quantile(each, 0.9)),
                                       "ci": interval(draws[name][n])})
            for s in SITES:
                out["per_site"][name][s].append(float(point[s]))

    for name in MODELS:
        print(f"\n{name}")
        print(pd.DataFrame(out["curve"][name]).join(pd.DataFrame(out["per_site"][name])).round(3).to_string())
        auc = {r["n"]: r["auc"] for r in out["curve"][name]}
        for a, b in ((20, 40), (40, 80), (60, 98), (80, 98)):
            print(f"  {a} -> {b}: {auc[b] - auc[a]:+.3f}, 95% CI "
                  f"{np.round(interval(draws[name][b] - draws[name][a]), 3)}")
    gap = [x["auc"] - z["auc"] for x, z in zip(*out["curve"].values())]
    print("\nLogistic minus XGBoost:", dict(zip(SIZES, np.round(gap, 3))), "CI at 98",
          np.round(interval(draws["Top 20 + logistic"][98] - draws["XGBoost"][98]), 3))

    print()
    print("One hospital or two, same number of people (top 20 + logistic)")
    out["one_vs_two"], mean_of = [], {}
    cases = [(s, 12, own) for own in (False, True) for s in SITES]
    cases += [("Magdeburg", 28, own) for own in (False, True)]
    for held_out, k, own in cases:
        runs = parallel(delayed(one_vs_two)(raw, samples, held_out, k, own, i)
                        for i in range(2 * REPEATS))
        pairs = {p: {held_out: pair_matrices(np.array([r[p] for r in runs]), samples)[held_out]}
                 for p in runs[0]}
        auc = {p: float(m[held_out].mean()) for p, m in pairs.items()}
        d = {p: boot_site(m, samples, weights)[held_out] for p, m in pairs.items()}
        a, b = [p for p in auc if p != "two"]
        row = {"tested_on": held_out, "n": 2 * k, "own_scale": own, "auc": auc,
               "gain": auc["two"] - (auc[a] + auc[b]) / 2, "ci": interval(d["two"] - (d[a] + d[b]) / 2)}
        out["one_vs_two"].append(row)
        if k == 12:
            mean_of.setdefault(own, []).append((row["gain"], d["two"] - (d[a] + d[b]) / 2))
        print(held_out, 2 * k, "own scale" if own else "", {p: round(v, 3) for p, v in auc.items()},
              f"gain {row['gain']:+.3f}", np.round(row["ci"], 3))
    for own, rows in mean_of.items():
        g, ci = float(np.mean([r[0] for r in rows])), interval(np.mean([r[1] for r in rows], axis=0))
        out[f"two_hospital_gain_own_scale_{own}"] = {"gain": g, "ci": ci}
        print(f"own scale {own}: mean gain from two hospitals (24 people) {g:+.3f}, {np.round(ci, 3)}")

    (DATA_PROCESSED / "learning_curve.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot(out["curve"], out["per_site"]["Top 20 + logistic"])


if __name__ == "__main__":
    main()
