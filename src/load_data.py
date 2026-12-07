"""Step 1: download, parse and summarise the Bader et al. 2020 CSF proteomics data.

Run:  python src/load_data.py

Outputs
  data/sources.json                    source URL and SHA-256 of each download (committed)
  data/processed/protein_matrix.csv    people x proteins, raw intensities, NaN = not detected
  data/processed/sample_info.csv       one row per person
  data/processed/protein_info.csv      protein id -> gene names and UniProt accessions
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, DATA_RAW, ROOT

PRIDE = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/05/PXD016278"
PROTEIN_ZIP = "proteingroupsreport_usedforanalysis"
SAMPLE_ZIP = "annotationofsamples_AM1.5.11"
SUFFIX = ".PG.Quantity"


def download() -> None:
    """Fetch the two PRIDE archives if missing, and record their checksums."""
    sources = {}
    for name in (PROTEIN_ZIP, SAMPLE_ZIP):
        url = f"{PRIDE}/{name}.zip"
        path = DATA_RAW / name / f"{name}.zip"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        sources[path.name] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    text = json.dumps(sources, indent=2) + "\n"
    (ROOT / "data" / "sources.json").write_text(text, encoding="utf-8")


def _open_member(name: str, extension: str):
    """Open the single file with this extension inside a downloaded archive."""
    archive = zipfile.ZipFile(DATA_RAW / name / f"{name}.zip")
    members = [m for m in archive.namelist() if m.endswith(extension)]
    if len(members) != 1:
        raise ValueError(f"Expected one {extension} in {name}.zip, found {members}")
    return archive.open(members[0])


def load_samples() -> pd.DataFrame:
    """One row per person in the final study set, indexed by mass-spec run name."""
    raw = pd.read_excel(_open_member(SAMPLE_ZIP, ".xlsx"))
    samples = pd.DataFrame(
        {
            "run": raw["sample name"].str.removesuffix(SUFFIX),
            "site": raw["collection site"],
            "age": raw["age"],
            "sex": raw["gender"],
            "label": raw["biochemical AD classification"],
            "clinical": raw["clinical AD diagnosis"],
            "mmse": raw["MMSE score"],
            "t_tau": raw["t-tau [ng/L]"],
            "p_tau": raw["p-tau [ng/L]"],
            "abeta42": raw["Abeta-42 [ng/L]"],
            "abeta_ratio": raw["Abeta ratio"],
        }
    )
    # The authors left the label empty for the 13 runs they excluded.
    samples = samples.dropna(subset=["label"]).set_index("run")
    samples["ad"] = samples["label"].map({"biochemical AD": 1, "biochemical control": 0})
    # The paper treats Magdeburg and Kiel as one cohort.
    samples["cohort"] = samples["site"].replace(
        {"Magdeburg": "Magdeburg/Kiel", "Kiel": "Magdeburg/Kiel"}
    )
    return samples.drop(columns="label")


def load_proteins() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (people x proteins intensities, protein annotation)."""
    raw = pd.read_csv(
        _open_member(PROTEIN_ZIP, ".csv"), na_values=["Filtered"], encoding="utf-8-sig"
    )
    # Name each protein by its first gene; add the accession where that is ambiguous.
    accession = raw["PG.ProteinGroups"].str.split(";").str[0]
    gene = raw["PG.Genes"].str.split(";").str[0].fillna(accession)
    protein_id = gene.where(~gene.duplicated(keep=False), gene + "|" + accession)
    # Some groups share a first accession too; number any that remain ambiguous.
    repeat = protein_id.groupby(protein_id).cumcount()
    protein_id = protein_id.where(repeat == 0, protein_id + "#" + (repeat + 1).astype(str))

    info = pd.DataFrame(
        {"gene": gene, "genes_all": raw["PG.Genes"], "accessions": raw["PG.ProteinGroups"]}
    ).set_index(protein_id.rename("protein"))

    values = raw.filter(like=SUFFIX).set_axis(info.index, axis=0)
    values.columns = values.columns.str.replace(r"^\[\d+\] ", "", regex=True).str.removesuffix(
        SUFFIX
    )
    return values.T.rename_axis("run"), info


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (X, samples, protein_info) with X and samples in the same row order."""
    samples = load_samples()
    matrix, info = load_proteins()
    missing = samples.index.difference(matrix.index)
    if len(missing):
        raise ValueError(f"{len(missing)} annotated runs have no protein data")
    matrix = matrix.loc[samples.index]
    if not (matrix.index.is_unique and matrix.columns.is_unique):
        raise ValueError("Run names and protein ids must be unique")
    return matrix, samples, info


def smd(values: pd.Series, ad: pd.Series) -> float:
    """Standardised mean difference, AD minus control, in pooled SD units."""
    case, control = values[ad == 1], values[ad == 0]
    return (case.mean() - control.mean()) / np.sqrt((case.var() + control.var()) / 2)


def balance_row(s: pd.DataFrame) -> dict:
    """Class balance and age/sex imbalance for one set of people."""
    row = {"n": len(s), "AD": int(s["ad"].sum()), "control": int((s["ad"] == 0).sum())}
    for name, group in (("AD", s[s["ad"] == 1]), ("control", s[s["ad"] == 0])):
        row[f"age_{name}"] = round(group["age"].median(), 1)
        row[f"%female_{name}"] = round(100 * (group["sex"] == "f").mean(), 0)
    if s["ad"].nunique() == 2:
        row["age_SMD"] = round(smd(s["age"], s["ad"]), 2)
        row["age_only_AUC"] = round(roc_auc_score(s["ad"], s["age"]), 2)
    return row


def summarise(matrix: pd.DataFrame, samples: pd.DataFrame) -> None:
    print(f"People x proteins: {matrix.shape[0]} x {matrix.shape[1]}")
    print(f"Missing values: {matrix.isna().mean().mean():.1%}")

    groups = {"ALL": samples, "ALL without Kiel": samples[samples["site"] != "Kiel"]}
    groups |= {site: samples[samples["site"] == site] for site in samples["site"].unique()}
    print("\nBalance by site")
    print(pd.DataFrame({k: balance_row(v) for k, v in groups.items()}).T.to_string())

    print("\nMissing annotations (of people)")
    print(samples.isna().sum().to_string())

    print("\nBiochemical label (rows: 1 = AD) vs clinical diagnosis")
    print(pd.crosstab(samples["ad"], samples["clinical"].fillna("not recorded")).to_string())

    # Re-derive the label from the published rule: is it really built from tau and amyloid?
    tested = samples.dropna(subset=["t_tau", "abeta42"])
    rule = (tested["t_tau"] > 400) & ((tested["abeta42"] < 550) | (tested["abeta_ratio"] < 0.065))
    print(f"\nPublished tau/amyloid rule reproduces {(rule == tested['ad']).sum()} "
          f"of {len(tested)} labels")
    print(f"AUC of the clinical t-tau test alone: "
          f"{roc_auc_score(tested['ad'], tested['t_tau']):.3f}")

    # Matching check: mass-spec tau should track the hospital's separate tau test.
    tau = np.log2(matrix.loc[tested.index, "MAPT"])
    rho = tau.corr(tested["t_tau"], method="spearman")
    print(f"Mass-spec MAPT vs clinical t-tau: Spearman {rho:.2f} (n={tau.notna().sum()})")


def main() -> None:
    download()
    matrix, samples, info = load()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(DATA_PROCESSED / "protein_matrix.csv")
    samples.to_csv(DATA_PROCESSED / "sample_info.csv")
    info.to_csv(DATA_PROCESSED / "protein_info.csv")
    summarise(matrix, samples)


if __name__ == "__main__":
    main()
