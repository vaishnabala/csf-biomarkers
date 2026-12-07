"""Step 3 check: do our results agree with the paper's own table (Dataset EV4)?

Run:  python src/compare_paper.py   (after src/differential.py)
Needs the paper's supplement, unzipped into data/raw/paper_supplement:
https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7266499/supplementaryFiles
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, DATA_RAW

EV4 = DATA_RAW / "paper_supplement" / "MSB-16-e9356-s006.xlsx"
PAPER_FOLD_CHANGE = {"Sweden": 13, "Magdeburg": 14, "Berlin": 15}  # column numbers, log10 scale
SIGNATURES = {"40-protein signature": 42, "26 also in Higginbotham et al.": 43}


def main():
    if not EV4.exists():
        sys.exit(f"Missing {EV4}. See the instructions at the top of this script.")
    paper = pd.read_excel(EV4, header=None).iloc[3:].set_index(0)
    ours = pd.read_csv(DATA_PROCESSED / "differential.csv", index_col=0)
    info = pd.read_csv(DATA_PROCESSED / "protein_info.csv", index_col=0)
    ours = ours.set_index(info.loc[ours.index, "accessions"])

    print("Correlation of fold changes, ours vs paper (the paper's Magdeburg includes Kiel)")
    for site, column in PAPER_FOLD_CHANGE.items():
        theirs = pd.to_numeric(paper[column]).reindex(ours.index) * np.log2(10)
        print(f"  {site}: {theirs.corr(ours[f'log2fc_{site}']):.2f}")
    for name, column in SIGNATURES.items():
        listed = paper.index[paper[column].notna()]
        found = ours[ours.index.isin(listed)]
        print(f"{name}: {len(listed)} proteins, {len(found)} pass our filter, "
              f"{(found['fdr'] < 0.05).sum()} of those have FDR < 5% here")


if __name__ == "__main__":
    main()
