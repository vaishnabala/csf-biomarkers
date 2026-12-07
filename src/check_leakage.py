"""Step 5 check: is "choosing proteins on everyone" really harmless here?

Run:  python src/check_leakage.py
1. Shuffled labels: the leak must show up (AUC above 0.5), or the switch is broken.
2. Real labels, different panel sizes: is the answer specific to 20 proteins?
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.models as models
import src.rigorous as rig
from src.config import SEED


def mean_auc(score, samples):
    return np.mean(list(rig.site_aucs(rig.pair_matrices(score, samples)).values()))


def main():
    raw, samples = rig.get_data()
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(100):
        fake = samples["ad"].groupby(samples["group"]).transform(
            lambda v: rng.permutation(v.to_numpy())).to_numpy()
        s = samples.assign(ad=fake)
        rows.append([mean_auc(rig.simple(raw, s), s), mean_auc(rig.simple(raw, s, select_all=True), s)])
    rows = np.array(rows)
    print(f"Shuffled labels, new-hospital test: honest {rows[:, 0].mean():.3f}, "
          f"leaky {rows[:, 1].mean():.3f}")

    print("Real labels, by number of proteins chosen")
    for k in (5, 10, 20, 50, 100):
        for module in (models, rig):
            module.top_proteins = lambda k=k: models.SelectKBest(models.f_classif, k=k)
        line = [mean_auc(rig.simple(raw, samples, select_all=leak), samples) for leak in (False, True)]
        cv = [np.mean([mean_auc(rig.simple(raw, samples, random_cv=True, select_all=leak, seed=SEED + i), samples)
                       for i in range(5)]) for leak in (False, True)]
        print(f"  k={k:3d}  new hospital: honest {line[0]:.3f} leaky {line[1]:.3f} ({line[1] - line[0]:+.3f})"
              f"   random CV: honest {cv[0]:.3f} leaky {cv[1]:.3f} ({cv[1] - cv[0]:+.3f})")


if __name__ == "__main__":
    main()
