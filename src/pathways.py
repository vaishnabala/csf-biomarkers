"""Step 10: pathway enrichment with g:Profiler. Run:  python src/pathways.py

Only public gene names are sent to the web service.

Output: data/processed/pathways.csv, pathways_results.json, figures/10_pathways.png,
        figures/10_background.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gprofiler import GProfiler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, SEED
from src.differential import covariates, fit_all
from src.plotting import BLUE, DX_COLOR, INK, INK_2, plt, save
from src.preprocess import ProteinCleaner
from src.qc import load_main

SOURCES = ["GO:BP", "GO:CC", "KEGG", "REAC"]
RANDOM_LISTS = 20
SHOWN = 6
SHOWN_SOURCES = {"KEGG": "KEGG", "REAC": "Reactome", "GO:CC": "cell location"}


def genes(proteins, info):
    return sorted(info.loc[proteins, "gene"].dropna().unique())


def enrich(query, background=None, sources=SOURCES):
    """Enriched terms (g:SCS-adjusted p < 0.05), against `background` or the whole genome."""
    scope = {"background": background, "domain_scope": "custom_annotated"} if background else {}
    return GProfiler(return_dataframe=True).profile(
        organism="hsapiens", query=query, sources=sources, user_threshold=0.05,
        significance_threshold_method="g_SCS", no_evidences=False, **scope)


def distinct(terms, n):
    """Strongest terms to display, skipping any that repeat the proteins of one already kept."""
    kept = []
    terms = terms[terms["source"].isin(SHOWN_SOURCES)]
    for _, row in terms.sort_values("p_value").iterrows():
        here = set(row["intersections"])
        if all(len(here & set(k["intersections"])) / len(here | set(k["intersections"])) < 0.8 for k in kept):
            kept.append(row)
        if len(kept) == n:
            break
    return pd.DataFrame(kept)


def plot_terms(tables):
    tables = {k: t for k, t in tables.items() if len(t)}
    heights = [len(t) for t in tables.values()]
    fig, axes = plt.subplots(len(tables), 1, figsize=(9, 0.34 * sum(heights) + 0.8 * len(tables)),
                             sharex=True, height_ratios=heights, squeeze=False)
    for ax, (name, t) in zip(axes[:, 0], tables.items()):
        x, pos = -np.log10(t["p_value"]), -np.arange(len(t))
        color = DX_COLOR["AD"] if "Higher" in name else DX_COLOR["Control"]
        ax.hlines(pos, 0, x, color=color, lw=1.5, alpha=0.5)
        ax.scatter(x, pos, s=12 + 4 * t["intersection_size"], color=color, edgecolors="white", zorder=3)
        for xi, yi, k, n in zip(x, pos, t["intersection_size"], t["term_size"]):
            ax.annotate(f"{k} of {n} measured", (xi, yi), xytext=(5 + np.sqrt(12 + 4 * k) / 2, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK_2)
        ax.set_yticks(pos, [f"{n[0].upper() + n[1:]} ({SHOWN_SOURCES[s]})" for n, s in zip(t["name"], t["source"])])
        ax.grid(axis="y", visible=False)
        ax.set(title=name, ylim=(pos[-1] - 0.7, 0.7))
        ax.set_xlim(0, 1.25 * max(-np.log10(q["p_value"].min()) for q in tables.values()))
    axes[-1, 0].set_xlabel("Strength of evidence: -log10(adjusted p)")
    fig.tight_layout()
    save(fig, "10_pathways.png")


def plot_background(counts):
    """counts[list][background] = number of 'significant' pathways."""
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    names = list(counts)
    for j, (bg, color) in enumerate((("Whole genome (wrong)", "#b9b9b9"), ("Measured proteins (right)", BLUE))):
        for i, name in enumerate(names):
            v, y = counts[name][bg], -i - 0.2 + 0.4 * (1 - j)
            ax.barh(y, v, height=0.36, color=color, label=bg if i == 0 else None)
            ax.annotate(f"{v:.0f}" if v >= 1 or v == 0 else f"{v:.1f}", (v, y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(-np.arange(len(names)), names)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    ax.set(title='How many pathways look "significant"?', xlabel="Number of pathways")
    ax.legend(title="Compared with", alignment="left", loc="center right")
    fig.tight_layout()
    save(fig, "10_background.png")


def main():
    diff = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0)
    info = pd.read_csv(DATA_PROCESSED / "protein_info.csv", index_col=0)
    diff = diff.drop(index="MAPT")
    sig = diff[diff["fdr"] < 0.05]
    background = genes(diff.index, info)
    lists = {"Higher in AD": genes(sig.index[sig["log2fc"] > 0], info),
             "Lower in AD": genes(sig.index[sig["log2fc"] < 0], info)}
    print("genes:", {k: len(v) for k, v in lists.items()}, "background", len(background))

    counts, right, rows = {}, {}, []
    for name, query in lists.items():
        wrong, right[name] = enrich(query), enrich(query, background)
        counts[name] = {"Whole genome (wrong)": len(wrong), "Measured proteins (right)": len(right[name])}
        rows.append(right[name].assign(list=name))
        print(f"\n{name}: {counts[name]}; top with the WRONG background: {wrong['name'].head(6).tolist()}")
        print(right[name].head(30)[["source", "name", "p_value", "term_size", "intersection_size"]].to_string())

    # Does the story survive adjustment for the brain-versus-blood mix of each sample?
    raw, samples = load_main()
    Y = ProteinCleaner(impute=False).fit_transform(raw)
    axis = pd.read_csv(DATA_PROCESSED / "sample_info_qc.csv", index_col=0)["brain_plasma"]
    adjusted = fit_all(Y, samples["ad"], covariates(samples).assign(axis=axis)).drop(index="MAPT")
    for name, sign in (("Higher in AD", 1), ("Lower in AD", -1)):
        hits = adjusted.index[(adjusted["fdr"] < 0.05) & (sign * adjusted["log2fc"] > 0)]
        query = genes(hits, info)
        terms = enrich(query, background)
        print(f"Adjusted for brain-plasma mix, {name}: {len(query)} genes {query}; {len(terms)} terms")
        if len(terms):
            kegg = terms[terms["source"].isin(["KEGG", "REAC"])]
            print(kegg[["source", "name", "p_value", "term_size", "intersection_size"]].head(10).to_string())

    rng = np.random.default_rng(SEED)
    n = len(lists["Higher in AD"])
    null = {"Whole genome (wrong)": [], "Measured proteins (right)": []}
    for _ in range(RANDOM_LISTS):
        query = sorted(rng.choice(background, n, replace=False))
        null["Whole genome (wrong)"].append(len(enrich(query)))
        null["Measured proteins (right)"].append(len(enrich(query, background)))
    print("\nRandom lists:", null)
    counts[f"Random list\n(average of {RANDOM_LISTS})"] = {k: float(np.mean(v)) for k, v in null.items()}

    pd.concat(rows).assign(intersections=lambda t: t["intersections"].str.join(" ")).drop(
        columns=["evidences", "parents", "description"], errors="ignore").to_csv(
        DATA_PROCESSED / "pathways.csv", index=False)
    (DATA_PROCESSED / "pathways_results.json").write_text(
        json.dumps({"counts": counts, "null": null, "sizes": {k: len(v) for k, v in lists.items()},
                    "background": len(background)}, indent=2), encoding="utf-8")
    shown = {f"{k} ({len(lists[k])} proteins)": distinct(t, SHOWN) for k, t in right.items() if len(t)}
    for k, t in shown.items():
        print("\n", k)
        for _, r in t.iterrows():
            print(f"  {r['name']} [{r['source']}] p={r['p_value']:.1e} {r['intersection_size']}/{r['term_size']}: "
                  f"{' '.join(sorted(r['intersections'])[:14])}")
    plot_terms(shown)
    plot_background(counts)


if __name__ == "__main__":
    main()
