"""Step 11: interactive summary. Run from the project folder:  streamlit run app/app.py"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
FIGURES = APP.parent / "figures"
CONTROL, AD, INK = "#6a4ce2", "#ec4647", "#191919"
ABOUT = {
    "YWHAZ": "14-3-3 protein, abundant in nerve cells",
    "YWHAG": "14-3-3 protein, abundant in nerve cells",
    "YWHAE": "14-3-3 protein. Treat with caution: often undetected at one hospital",
    "ALDOA": "Enzyme that breaks down sugar",
    "SMOC1": "Found around amyloid plaques",
    "SPP1": "Osteopontin, linked to inflammation",
    "GDA": "Enzyme that breaks down guanine",
    "HPRT1": "Enzyme that recycles DNA building blocks",
    "PKM": "Enzyme that breaks down sugar",
    "GOT2": "Enzyme of energy and amino-acid metabolism",
    "SERPINF1": "PEDF, a protein that protects nerve cells",
    "MIF": "Immune signalling protein",
    "NID2": "Part of the scaffold around blood vessels",
    "STMN1": "Helps nerve cells change shape",
    "IMPA1": "Enzyme of cell signalling",
}

st.set_page_config(page_title="CSF biomarkers: honest vs naive", page_icon="🧠", layout="wide")


@st.cache_data
def load():
    panel = json.loads((APP / "panel.json").read_text(encoding="utf-8"))
    return panel, pd.read_csv(APP / "proteins.csv")


panel, proteins = load()
CONTROLS, CASES = np.array(panel["control_scores"]), np.array(panel["ad_scores"])


def picture(name, caption):
    st.image(str(FIGURES / name), caption=caption)


def result_tab():
    st.subheader("Common mistakes made an Alzheimer's test look better than it is")
    a, b, c = st.columns(3)
    a.metric("Naive AUC", "0.92", help="Five common pipeline mistakes, 197 people")
    b.metric("Honest AUC", "0.85", help="Tested on hospitals the model never saw, 181 people. 95% CI 0.79 to 0.90")
    c.metric("Inflation", "+0.07", help="95% CI 0.02 to 0.12")
    st.markdown(
        "**AUC** is the chance that a person with Alzheimer's disease (AD) scores higher than a person "
        "without it: 0.5 is guessing, 1 is perfect. The naive pipeline suggests **8%** of such pairs are ranked "
        "wrongly. The honest figure is **15%**.")
    left, right = st.columns(2)
    with left:
        picture("05_inflation.png", "Each mistake alone has a small effect. Together they add 0.07.")
    with right:
        picture("04_naive.png", "With shuffled labels the AUC should be 0.5. The naive pipeline still reports 0.69.")
    picture("05_auc.png", "Honest results. Each model is tested on a hospital it never saw.")


def protein_tab():
    st.subheader("Which proteins are worth following up?")
    st.markdown("261 candidates ranked on five criteria: effect size, FDR, hospital agreement, model importance "
                "and selection frequency. **YWHAZ, YWHAG and ALDOA** stay in the top 10 whatever the weights.")
    table = proteins.assign(about=proteins["protein"].map(ABOUT), top10_share=100 * proteins["top10_share"],
                            selection=100 * proteins["selection"])
    st.dataframe(
        table[["rank", "protein", "about", "direction", "topsis", "top10_share", "selection"]],
        hide_index=True, height=385,
        column_config={
            "rank": "Rank", "protein": "Protein", "about": st.column_config.TextColumn("What it is", width="large"),
            "direction": "Direction",
            "topsis": st.column_config.ProgressColumn("TOPSIS score", format="%.2f", min_value=0, max_value=1),
            "top10_share": st.column_config.NumberColumn("In top 10", format="%.0f%%", help="Share of 1,000 random weightings"),
            "selection": st.column_config.NumberColumn("Chosen by LASSO", format="%.0f%%", help="Share of 1,000 resamples"),
        })
    left, right = st.columns(2)
    with left:
        picture("06_stability.png", "Only four proteins are clearly more stable than chance.")
    with right:
        picture("10_pathways.png", "Proteins higher in AD are mostly sugar-breaking enzymes. The lower ones are mostly blood proteins.")


def set_preset():
    values = panel["typical_ad"] if st.session_state.preset == "Typical AD" else [0.0] * len(panel["proteins"])
    for name, v in zip(panel["proteins"], values):
        st.session_state[f"z_{name}"] = float(v)


def score_chart(score):
    data = pd.DataFrame({"score": np.r_[CONTROLS, CASES],
                         "group": ["Control"] * len(CONTROLS) + ["AD"] * len(CASES)})
    low, high = min(data["score"].min(), score) - 0.5, max(data["score"].max(), score) + 0.5
    x = alt.X("score:Q", bin=alt.Bin(step=0.5), title="Score (right = more like the AD group)",
              scale=alt.Scale(domain=[float(np.floor(low)), float(np.ceil(high))]))
    bars = alt.Chart().mark_bar().encode(
        x=x, y=alt.Y("count()", title="People"),
        color=alt.Color("group:N", legend=None, scale=alt.Scale(domain=["Control", "AD"], range=[CONTROL, AD])),
        tooltip=[alt.Tooltip("count()", title="People")])
    rule = alt.Chart().mark_rule(color=INK, strokeWidth=3).encode(x=alt.datum(score))
    return alt.layer(bars, rule, data=data).properties(height=120, width=500).facet(
        row=alt.Row("group:N", sort=["Control", "AD"], title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=14)))


def score_tab():
    st.subheader("Demonstration risk score")
    st.warning("**Not a medical test.** It has not been tested on new patients. It cannot tell anyone whether they have AD.")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown("**Protein levels**, in standard deviations from the average control (0 = average)")
        st.radio("Start from", ["Average control", "Typical AD"], key="preset", horizontal=True, on_change=set_preset)
        z = []
        for name in panel["proteins"]:
            st.session_state.setdefault(f"z_{name}", 0.0)
            z.append(st.slider(name, -3.0, 5.0, step=0.1, key=f"z_{name}", help=ABOUT[name]))
    z, w = np.array(z), np.array(panel["weights"])
    score = float(panel["intercept"] + w @ z)
    with right:
        a, b = st.columns(2)
        a.metric("Higher than this share of controls", f"{100 * np.mean(CONTROLS < score):.0f}%")
        b.metric("Higher than this share of AD cases", f"{100 * np.mean(CASES < score):.0f}%")
        st.altair_chart(score_chart(score))
        st.caption("Black line = this profile. Bars = the 181 people the score was built from, so the two groups "
                   "look better separated here than they would in new patients.")
        st.markdown("**What pushes the score**")
        push = pd.DataFrame({"protein": panel["proteins"], "push": w * z})
        st.altair_chart(alt.Chart(push).mark_bar(size=16).encode(
            x=alt.X("push:Q", title="Left = towards control, right = towards AD", scale=alt.Scale(domain=[-4, 4], clamp=True)),
            y=alt.Y("protein:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.condition("datum.push > 0", alt.value(AD), alt.value(CONTROL)),
            tooltip=["protein", alt.Tooltip("push:Q", format="+.2f", title="Push")]).properties(height=200))
    st.markdown(
        "**Why no percentage risk?** At new hospitals our models' percentages were wrong. XGBoost, for example, "
        "predicted 26% AD in Sweden when the truth was 48%. Ranking people worked better than percentages.")
    st.markdown(
        f"**Why is the reported accuracy 0.85?** These five proteins were chosen using all 181 people, so their own "
        f"AUC at held-out hospitals ({panel['optimistic_auc']:.2f}) is too optimistic. 0.85 is the AUC of the rigorous "
        "20-protein pipeline, which chose its proteins without seeing the test hospital.")


def limits_tab():
    st.subheader("What this project cannot show")
    st.markdown("""
- **Small study.** 181 people from three hospitals, and no new cohort.
- **Hospital and instrument are tangled.** Sweden was measured on a different instrument, so the two effects cannot be separated.
- **The AD label comes from tau and amyloid tests.** We removed tau from the models, but proteins that follow tau still benefit.
- **It does not beat existing tests.** Tau alone reaches 0.91 to 0.92 here, although it helps define the label.
- **Cause is unknown.** Raised proteins may simply leak from damaged nerve cells, which also happens in other brain diseases.
- **Other dementias were not studied**, so we do not know whether the proteins are specific to AD.
""")
    st.subheader("Sources")
    st.markdown("""
This is an independent **reproduction and extension** using public data.

- **Data:** Bader et al. (2020), *Molecular Systems Biology* 16: e9356. [doi:10.15252/msb.20199356](https://doi.org/10.15252/msb.20199356)
- **Published panel re-tested:** van Zalm et al. (2023), *Cell Reports Medicine* 4: 101005. [doi:10.1016/j.xcrm.2023.101005](https://doi.org/10.1016/j.xcrm.2023.101005)
- **Code:** [github.com/vaishnabala/cbr-csf-biomarkers](https://github.com/vaishnabala/cbr-csf-biomarkers)
""")


st.header("How much do pipeline mistakes inflate Alzheimer's biomarkers?")
st.caption("A reproduction and extension using public spinal-fluid (CSF) protein data")
for tab, draw in zip(st.tabs(["Main result", "Proteins", "Risk score", "Limits"]),
                     (result_tab, protein_tab, score_tab, limits_tab)):
    with tab:
        draw()
