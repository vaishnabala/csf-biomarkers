# How to run this project and see the output

All commands are for the VS Code terminal (PowerShell), opened **in the project folder**. In VS Code: *Terminal > New Terminal*.

## 1. Just see the results (2 minutes, nothing to run again)

**Open the app:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Your browser opens at `http://localhost:8501`. If it does not, paste that address in yourself. Press `Ctrl+C` in the terminal to stop.

| Tab | What you see |
|---|---|
| Main result | Naive AUC 0.92, honest AUC 0.85, and what each mistake costs |
| Proteins | The ranked candidates |
| Risk score | Five sliders. Try "Typical AD" |
| Limits | What the project cannot show |

**Or read the files:**

- `README.md`: the summary. In VS Code press `Ctrl+Shift+V` for the formatted view.
- `docs/writeup.pdf`: the two-page report.
- `figures/`: every chart. Click one to open it.

## 2. First time on a new computer

You need Python 3.12 and an internet connection.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Run the whole analysis again (about 30 minutes)

```powershell
.\.venv\Scripts\python.exe run_all.py
```

This runs all 12 scripts in order and stops at the first error. To continue from one step, add its name:

```powershell
.\.venv\Scripts\python.exe run_all.py stability
```

To run a single script:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/qc.py
```

## 4. The sequence

```
 load_data           download the data
     |
    qc               clean it, look for problems
     |
 differential        which proteins differ in AD?
     |
   naive             the pipeline with mistakes        -> AUC 0.92
     |
  rigorous           the honest pipeline               -> AUC 0.85
     |
 check_leakage       double-check a surprising result
     |
 stability           which proteins are dependable?
     |
 learning_curve      would more people help?
     |
 replication         test a published panel            -> AUC 0.82
     |
   topsis            rank the candidates               -> YWHAZ first
     |
  pathways           what do these proteins do?
     |
 final_panel         prepare the app's files
     |
   app/app.py        the interactive summary
```

Each script saves files that later ones read, so **keep this order**. `preprocess.py`, `models.py`, `plotting.py` and `config.py` are shared helpers: you never run them directly.

## 5. What each script produces

Each script prints its numbers in the terminal. Charts go to `figures/` and tables to `data/processed/`.

| Step | Script | Time | Chart to open | Look for |
|---|---|---|---|---|
| 1 | `load_data.py` | 2 s* | none | 197 people x 1,542 proteins |
| 2 | `qc.py` | 5 s | `02_pca.png` | People cluster by hospital, not by disease |
| 3 | `differential.py` | 15 s | `03_volcano.png` | 262 proteins differ; tau is first |
| 4 | `naive.py` | 40 s | `04_naive.png` | AUC 0.92, but 0.69 on shuffled labels |
| 5 | `rigorous.py` | 9 min | `05_inflation.png`, `05_auc.png` | AUC 0.85; inflation +0.07 |
| 5 | `check_leakage.py` | 5 min | none | Shuffled labels: honest 0.50, leaky 0.65 |
| 6 | `stability.py` | 1.5 min | `06_stability.png` | Four proteins clearly past the chance limit |
| 7 | `learning_curve.py` | 5 min | `07_learning_curve.png` | Logistic still rising at 98 people |
| 8 | `replication.py` | 6 min | `08_replication.png` | Panel 0.82, and ALDOA alone 0.82 |
| 9 | `topsis.py` | 3 s | `09_topsis.png` | YWHAZ first |
| 10 | `pathways.py` | 70 s | `10_background.png` | Random lists: 123 pathways against 0 |
| 11 | `final_panel.py` | 5 s | none (writes `app/panel.json`) | Five-protein panel |

\* Longer the first time, while the data download.

Random seeds are fixed, so you should get the same numbers each time. Two exceptions: label positions in `03_volcano.png` can move slightly, and `pathways.py` may change when the g:Profiler website updates its database.

## 6. If something goes wrong

| Message | Fix |
|---|---|
| `.venv\Scripts\python.exe is not recognized` or `cannot find the path` | You are not in the project folder, or section 2 has not been done |
| `No module named ...` | Run the `pip install` command in section 2 |
| `FileNotFoundError: ... data\processed\...` | An earlier script has not run. Use `run_all.py` |
| `Port 8501 is already in use` | The app is already open. Or add `--server.port 8502` |
| Connection error in `pathways.py` | Check the internet, then `run_all.py pathways` |
