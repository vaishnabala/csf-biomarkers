"""Step 5: the RIGOROUS pipeline, and the cost of each mistake. Run:  python src/rigorous.py

Rigorous = no Kiel, no MAPT, leave-one-cohort-out, everything learned on training sites only.
Headline measure, fixed in advance: the mean of the three held-out-site AUCs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.special import logit
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.load_data import load
from src.models import (LASSO_GRID, XGB_GRID, lasso, logistic, selecting, top_proteins,
                        xgboost_tunable)
from src.plotting import AXIS, BLUE, INK, INK_2, SITE_COLOR, SITE_MARKER, plt, save
from src.preprocess import ProteinCleaner

SITES = list(SITE_COLOR)
BOOTSTRAPS, REPEATS, SHUFFLES = 5000, 20, 200
MISTAKES = {
    "random_cv": "Random CV instead of new hospital",
    "select_all": "Choose proteins using everyone",
    "clean_all": "Clean and scale using everyone",
    "tau": "Keep tau (defines the label)",
    "kiel": "Keep Kiel (young controls)",
}


# ---------- data and evaluation ----------

def get_data(kiel=False, tau=False):
    raw, samples, _ = load()
    samples = samples.assign(group=samples["site"].replace({"Kiel": "Magdeburg"}))
    if not kiel:
        keep = samples["site"] != "Kiel"
        raw, samples = raw[keep], samples[keep]
    return (raw if tau else raw.drop(columns="MAPT")), samples


def pair_matrices(predictions, samples):
    """Per site: how often each AD person outscores each control (averaged over CV repeats)."""
    P = np.atleast_2d(predictions)
    out = {}
    for site in SITES:
        here = (samples["group"] == site).to_numpy()
        y = samples["ad"].to_numpy()
        pos, neg = P[:, here & (y == 1)], P[:, here & (y == 0)]
        diff = pos[:, :, None] - neg[:, None, :]
        out[site] = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=0)
    return out


def site_aucs(pairs):
    return {s: m.mean() for s, m in pairs.items()}


def boot_weights(samples):
    """Bootstrap counts within site x diagnosis, generated once so comparisons are paired.

    Kiel people get their own draw, appended after the Magdeburg controls.
    """
    rng = np.random.default_rng(SEED)
    weights = {}
    for site in SITES:
        here = samples[samples["group"] == site]
        for d in (1, 0):
            n = int((here["ad"] == d).sum())
            weights[site, d] = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS) / n
    weights["kiel"] = rng.multinomial(16, np.full(16, 1 / 16), size=BOOTSTRAPS) / 16
    return weights


def boot_site(pairs, samples, weights):
    """Bootstrap AUC draws for each site."""
    draws = {}
    for site, m in pairs.items():
        wp, wn = weights[site, 1], weights[site, 0]
        if m.shape[1] != wn.shape[1]:  # Kiel included: place its weights in row order
            here = samples[(samples["group"] == site) & (samples["ad"] == 0)]
            is_kiel = (here["site"] == "Kiel").to_numpy()
            full = np.zeros((BOOTSTRAPS, len(here)))
            full[:, ~is_kiel] = wn * (~is_kiel).mean()
            full[:, is_kiel] = weights["kiel"] * is_kiel.mean()
            wn = full
        draws[site] = np.einsum("bi,ij,bj->b", wp, m, wn, optimize=True)
    return draws


def interval(draws):
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


# ---------- the main models: nested leave-one-cohort-out ----------

def inner_splits(samples):
    strata = samples["group"] + samples["ad"].astype(str)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return list(folds.split(np.zeros(len(samples)), strata))


def tuned(kind, samples_train, cleaner=True):
    """Pipeline tuned on training people only; cleaning is re-fitted in every inner fold."""
    steps = [("clean", ProteinCleaner()), ("scale", StandardScaler())] if cleaner else []
    if kind == "LASSO":
        steps, grid = steps + [("lasso", lasso())], LASSO_GRID
    else:
        steps, grid = steps + [("xgb", xgboost_tunable())], XGB_GRID
    return GridSearchCV(Pipeline(steps), grid, scoring="roc_auc", cv=inner_splits(samples_train))


def within_site_z(X, groups):
    g = X.groupby(groups)
    return ((X - g.transform("mean")) / g.transform("std").replace(0, 1)).fillna(0)


def loco_tuned(kind, raw, samples, own_site_scaling=False):
    """Returns (held-out probabilities, tuned models by held-out site)."""
    p, models = np.zeros(len(samples)), {}
    for site in SITES:
        test = (samples["group"] == site).to_numpy()
        tr, te = raw[~test], raw[test]
        s_tr, s_te = samples[~test], samples[test]
        if own_site_scaling:
            c = ProteinCleaner().fit(tr)
            tr = within_site_z(c.transform(tr), s_tr["group"])
            te = within_site_z(c.transform(te), s_te["group"])
        search = tuned(kind, s_tr, cleaner=not own_site_scaling).fit(tr, s_tr["ad"])
        p[test] = search.predict_proba(te)[:, 1]
        models[site] = search
    return p, models


def loco_clinical(samples):
    """Baseline: what do age and sex alone achieve?"""
    X = np.column_stack([samples["age"], samples["sex"] == "f"]).astype(float)
    p = np.zeros(len(samples))
    for site in SITES:
        test = (samples["group"] == site).to_numpy()
        model = make_pipeline(StandardScaler(), logistic()).fit(X[~test], samples["ad"][~test])
        p[test] = model.predict_proba(X[test])[:, 1]
    return p


# ---------- one simple model, with switchable mistakes ----------

def simple(raw, samples, random_cv=False, select_all=False, clean_all=False, seed=SEED, y=None):
    """Top 20 proteins + logistic regression. Returns one out-of-sample score per person."""
    y = samples["ad"].to_numpy() if y is None else y
    if random_cv:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(raw, y)
    else:
        g = samples["group"].to_numpy()
        splits = [(np.where(g != s)[0], np.where(g == s)[0]) for s in SITES]

    everyone = ProteinCleaner().fit_transform(raw) if (select_all or clean_all) else None
    chosen = None
    if select_all:
        chosen = everyone.columns[top_proteins().fit(everyone, y).get_support()]

    score = np.zeros(len(y))
    for train, test in splits:
        if clean_all:
            Z = (everyone - everyone.mean()) / everyone.std(ddof=0)
            tr, te = Z.iloc[train], Z.iloc[test]
        else:
            c = ProteinCleaner().fit(raw.iloc[train])
            tr, te = c.transform(raw.iloc[train]), c.transform(raw.iloc[test])
        if select_all:
            use = [p for p in chosen if p in tr.columns]
            tr, te = tr[use], te[use]
            model = make_pipeline(StandardScaler(), logistic()) if not clean_all else logistic()
        else:
            model = selecting(logistic()) if not clean_all else make_pipeline(top_proteins(), logistic())
        # Log-odds, not probability: ranking is identical and extreme scores do not tie.
        score[test] = model.fit(tr.to_numpy(), y[train]).decision_function(te.to_numpy())
    return score


def run_simple(**flags):
    raw, samples = get_data(flags.pop("kiel", False), flags.pop("tau", False))
    seeds = [SEED + i for i in range(REPEATS)] if flags.get("random_cv") else [SEED]
    P = np.array([simple(raw, samples, seed=s, **flags) for s in seeds])
    return P, samples


# ---------- figures ----------

def plot_auc(table):
    names = list(table)
    columns = [*SITES, "Mean"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 0.62 * len(names) + 1.5), sharey=True, sharex=True)
    for ax, col in zip(axes, columns):
        color, marker = SITE_COLOR.get(col, INK), SITE_MARKER.get(col, "D")
        for i, name in enumerate(names):
            v, (lo, hi) = table[name][col]["auc"], table[name][col]["ci"]
            ax.plot([lo, hi], [-i, -i], color=color, lw=2, solid_capstyle="round")
            ax.scatter(v, -i, color=color, marker=marker, zorder=3, **{"s": 60, "edgecolors": "white"})
            ax.annotate(f"{v:.2f}", (v, -i), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.axvline(0.5, color=AXIS, lw=1.2)
        ax.grid(axis="y", visible=False)
        ax.set(title="Mean of 3 sites" if col == "Mean" else f"Tested on {col}", xlabel="AUC",
               xlim=(0.35, 1.03), ylim=(-len(names) + 0.5, 0.6))
    axes[0].set_yticks([-i for i in range(len(names))], names)
    fig.tight_layout()
    save(fig, "05_auc.png")


def plot_inflation(rows, base, total):
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ordered = sorted(rows.items(), key=lambda kv: -kv[1]["delta"]) + [("All five mistakes together", total)]
    for i, (name, r) in enumerate(ordered):
        pos = -i - (0.35 if i == len(rows) else 0)
        color = INK if i == len(rows) else BLUE
        ax.barh(pos, r["delta"], height=0.5, color=color)
        ax.plot(r["ci"], [pos, pos], color=INK_2, lw=1.5)
        ax.annotate(f"{r['delta']:+.3f}", (max(r["ci"][1], r["delta"], 0), pos), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9.5)
    ax.set_yticks([-i - (0.35 if i == len(rows) else 0) for i in range(len(ordered))],
                  [n for n, _ in ordered])
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    ax.set(title=f"Change in AUC from each mistake (honest AUC = {base:.2f})",
           xlabel="Change in mean site AUC (line = 95% CI)")
    fig.tight_layout()
    save(fig, "05_inflation.png")


def plot_calibration(probabilities, samples):
    fig, axes = plt.subplots(1, len(probabilities), figsize=(11, 4.9), sharex=True, sharey=True)
    for ax, (name, p) in zip(axes, probabilities.items()):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.2)
        for site in SITES:
            m = (samples["group"] == site).to_numpy()
            d = pd.DataFrame({"p": p[m], "y": samples["ad"].to_numpy()[m]})
            b = d.groupby(pd.qcut(d["p"].rank(method="first"), 4), observed=True).mean()
            ax.plot(b["p"], b["y"], color=SITE_COLOR[site], lw=2, marker=SITE_MARKER[site],
                    ms=8, mec="white", label=f"{site} ({m.sum()})")
        ax.set(title=name, xlabel="Predicted probability of AD", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    axes[0].set_ylabel("Actual share with AD")
    axes[0].legend(loc="upper left", title="Held-out site", alignment="left")
    fig.tight_layout(w_pad=3)
    save(fig, "05_calibration.png")


def plot_shap(S, V, top=12):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("level", [BLUE, "#d9d9d9", "#ec4647"])
    order = S.abs().mean().sort_values(ascending=False).index[:top]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    for i, p in enumerate(order):
        level = V[p].rank(pct=True)
        sc = ax.scatter(S[p], -i + rng.uniform(-0.22, 0.22, len(S)), c=level, cmap=cmap, s=16,
                        vmin=0, vmax=1, linewidths=0, alpha=0.85)
    ax.axvline(0, color=AXIS, lw=1.2)
    ax.set_yticks([-i for i in range(top)], [p.split("|")[0] for p in order])
    ax.grid(axis="y", visible=False)
    ax.set(title="What drives XGBoost's predictions (held-out people)",
           xlabel="SHAP value (right = pushes towards AD)")
    bar = fig.colorbar(sc, ax=ax, ticks=[0, 1], aspect=30, pad=0.02)
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label("Protein level", color=INK_2)
    bar.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "05_shap.png")


# ---------- run ----------

def explain(models, raw, samples):
    """SHAP values of the tuned XGBoost models on the people each one never saw."""
    S, V = [], []
    for site, search in models.items():
        pipe = search.best_estimator_
        test = raw[(samples["group"] == site).to_numpy()]
        clean = pipe["clean"].transform(test)
        Z = pipe["scale"].transform(clean)
        contrib = pipe["xgb"].get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
        S.append(pd.DataFrame(contrib, test.index, clean.columns))
        V.append(clean)
    return pd.concat(S).fillna(0), pd.concat(V)


def main():
    raw, samples = get_data()
    y = samples["ad"].to_numpy()
    weights = boot_weights(samples)
    out = {}

    p_lasso, m_lasso = loco_tuned("LASSO", raw, samples)
    p_xgb, m_xgb = loco_tuned("XGBoost", raw, samples)
    P_simple, _ = run_simple()
    predictions = {
        "LASSO": p_lasso,
        "XGBoost": p_xgb,
        "Top 20 + logistic": P_simple[0],
        "LASSO, own-site scaling": loco_tuned("LASSO", raw, samples, True)[0],
        "XGBoost, own-site scaling": loco_tuned("XGBoost", raw, samples, True)[0],
        "Age and sex only": loco_clinical(samples),
    }
    table = {}
    for name, p in predictions.items():
        pairs = pair_matrices(p, samples)
        draws, point = boot_site(pairs, samples, weights), site_aucs(pairs)
        table[name] = {s: {"auc": float(point[s]), "ci": interval(draws[s])} for s in SITES}
        table[name]["Mean"] = {"auc": float(np.mean(list(point.values()))),
                               "ci": interval(np.mean(list(draws.values()), axis=0))}
    out["models"] = table
    print("AUC (95% CI), tested on each held-out site")
    print(pd.DataFrame({n: {c: f"{v['auc']:.2f} ({v['ci'][0]:.2f}-{v['ci'][1]:.2f})" for c, v in r.items()}
                        for n, r in table.items()}).T.to_string())
    for site in SITES:
        coef = m_lasso[site].best_estimator_["lasso"].coef_[0]
        kept = m_lasso[site].best_estimator_["clean"].kept_
        print(f"hold out {site}: LASSO {m_lasso[site].best_params_}, {np.sum(coef != 0)} proteins "
              f"{[kept[i] for i in np.argsort(-abs(coef))[:8]]}; XGB {m_xgb[site].best_params_}")

    print("\nCalibration of held-out probabilities (ideal slope 1, intercept 0)")
    out["calibration"] = {}
    for name in list(predictions)[:2] + list(predictions)[3:5]:
        p = np.clip(predictions[name], 1e-4, 1 - 1e-4)
        fit = sm.Logit(y, sm.add_constant(logit(p))).fit(disp=0)
        row = {"brier": brier_score_loss(y, p), "slope": fit.params[1], "intercept": fit.params[0]}
        row |= {f"pred_{s}": p[(samples["group"] == s).to_numpy()].mean() for s in SITES}
        out["calibration"][name] = {k: float(v) for k, v in row.items()}
    out["calibration"]["actual"] = {f"pred_{s}": float(y[(samples['group'] == s).to_numpy()].mean()) for s in SITES}
    print(pd.DataFrame(out["calibration"]).T.round(2).to_string(),
          f"\nBrier of always guessing the overall rate: {y.mean() * (1 - y.mean()):.2f}")

    # ----- the cost of each mistake -----
    base_pairs = pair_matrices(P_simple, samples)
    base = np.mean(list(site_aucs(base_pairs).values()))
    base_draws = np.mean(list(boot_site(base_pairs, samples, weights).values()), axis=0)

    def measure(flags):
        P, s = run_simple(**{f: True for f in flags})
        pairs = pair_matrices(P, s)
        draws = np.mean(list(boot_site(pairs, s, weights).values()), axis=0)
        auc = np.mean(list(site_aucs(pairs).values()))
        pooled = np.mean([roc_auc_score(s["ad"], row) for row in P])
        return {"auc": float(auc), "delta": float(auc - base), "ci": interval(draws - base_draws),
                "pooled_auc": float(pooled)}

    print(f"\nOne mistake at a time (honest baseline {base:.3f}, "
          f"95% CI {np.round(interval(base_draws), 3)}, pooled {roc_auc_score(y, P_simple[0]):.3f})")
    single = {label: measure([flag]) for flag, label in MISTAKES.items()}
    total = measure(list(MISTAKES))
    show = lambda d: pd.DataFrame(d).T.assign(ci=lambda t: t["ci"].map(lambda c: f"{c[0]:+.3f} to {c[1]:+.3f}"))
    print(show(single | {"ALL FIVE": total}).to_string())
    print("\nAdded cumulatively")
    flags, cumulative = [], {}
    for flag, label in MISTAKES.items():
        flags.append(flag)
        cumulative["+ " + label] = measure(flags)
    print(show(cumulative).to_string())
    out["mistakes"] = {"baseline": float(base), "baseline_ci": interval(base_draws), "single": single,
                       "all": total, "cumulative": cumulative}

    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(SHUFFLES):
        fake = samples["ad"].groupby(samples["group"]).transform(lambda v: rng.permutation(v.to_numpy())).to_numpy()
        score = simple(raw, samples, y=fake)
        null.append(np.mean(list(site_aucs(pair_matrices(score, samples.assign(ad=fake))).values())))
    out["shuffled"] = {"mean": float(np.mean(null)), "ci": interval(null)}
    print(f"\nShuffled labels, rigorous pipeline: {np.mean(null):.3f} (95% of runs {np.round(interval(null), 2)})")

    raw_tau, s_tau = get_data(tau=True)
    tau = np.log2(raw_tau["MAPT"]).fillna(np.log2(raw_tau["MAPT"]).min())
    pairs = pair_matrices(tau.to_numpy(), s_tau)
    print("MAPT alone:", {k: round(float(v), 2) for k, v in site_aucs(pairs).items()},
          "missing by site:", raw_tau["MAPT"].isna().groupby(s_tau["site"]).mean().round(2).to_dict())

    S, V = explain(m_xgb, raw, samples)
    S.to_csv(DATA_PROCESSED / "shap_values.csv")
    print("Top SHAP:", S.abs().mean().sort_values(ascending=False).head(12).round(3).to_dict())
    pd.DataFrame(predictions, index=samples.index).to_csv(DATA_PROCESSED / "loco_predictions.csv")
    (DATA_PROCESSED / "rigorous_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    plot_auc(table)
    plot_inflation(single, base, total)
    plot_calibration({"LASSO": p_lasso, "XGBoost": p_xgb}, samples)
    plot_shap(S, V.loc[S.index])


if __name__ == "__main__":
    main()
