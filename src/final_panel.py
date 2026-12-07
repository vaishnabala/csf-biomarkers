"""Step 11: the demonstration panel, and the small files the app reads.
Run:  python src/final_panel.py

Output: app/panel.json, app/proteins.csv (committed, so the app runs without the data)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, ROOT
from src.models import logistic
from src.preprocess import ProteinCleaner
from src.replication import folds, mean_auc, panel_scores
from src.rigorous import SITES, boot_site, boot_weights, get_data, interval, pair_matrices

# Top six of Step 9 without YWHAE, which failed the checks of Steps 6 and 9.
PANEL = ["YWHAZ", "YWHAG", "ALDOA", "SMOC1", "SPP1|P10451-5"]


def control_z(X, samples):
    """SDs above the average control of the same hospital."""
    out = X.copy()
    for s in SITES:
        here = samples["group"] == s
        ref = X[here & (samples["ad"] == 0)]
        out[here] = (X[here] - ref.mean()) / ref.std()
    return out


def main():
    raw, samples = get_data()
    y = samples["ad"]

    # Too optimistic on purpose: these proteins were chosen using all these people.
    score = panel_scores(PANEL, folds(raw, samples))
    pairs = pair_matrices(score, samples)
    ci = interval(np.mean(list(boot_site(pairs, samples, boot_weights(samples)).values()), axis=0))
    optimistic = mean_auc(score, samples)

    Z = control_z(ProteinCleaner().fit_transform(raw)[PANEL], samples)
    model = logistic().fit(Z.to_numpy(), y)
    scores = model.decision_function(Z.to_numpy())
    names = [p.split("|")[0] for p in PANEL]
    out = {"proteins": names, "weights": model.coef_[0].round(4).tolist(),
           "intercept": round(float(model.intercept_[0]), 4),
           "typical_ad": Z[y == 1].median().round(1).tolist(),
           "range_p1_p99": Z.quantile([0.01, 0.99]).T.round(1).to_numpy().tolist(),
           "control_scores": np.sort(scores[y == 0]).round(2).tolist(),
           "ad_scores": np.sort(scores[y == 1]).round(2).tolist(),
           "optimistic_auc": round(optimistic, 3), "optimistic_ci": [round(v, 3) for v in ci]}
    (ROOT / "app").mkdir(exist_ok=True)
    (ROOT / "app" / "panel.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in out.items() if not k.endswith("_scores")})
    print("In-sample AUC", round(roc_auc_score(y, scores), 3))

    t = pd.read_csv(DATA_PROCESSED / "topsis.csv", index_col=0).head(15)
    d = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0).loc[t.index]
    pd.DataFrame({"rank": t["rank"], "protein": [p.split("|")[0] for p in t.index],
                  "direction": np.where(t["up_in_ad"], "Higher in AD", "Lower in AD"),
                  "topsis": t["score"].round(3), "top10_share": t["top10_share"].round(3),
                  "effect_sd": d["effect_sd"].round(2), "fdr": d["fdr"],
                  "selection": t["selection"].round(3)}).to_csv(ROOT / "app" / "proteins.csv", index=False)


if __name__ == "__main__":
    main()
