"""Run every analysis step in order, stopping at the first error.

    .venv/Scripts/python.exe run_all.py            everything (about 30 minutes)
    .venv/Scripts/python.exe run_all.py topsis     start from that step
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["load_data", "qc", "differential", "naive", "rigorous", "check_leakage", "stability",
         "learning_curve", "replication", "topsis", "pathways", "final_panel"]


def main():
    start = sys.argv[1].removesuffix(".py") if len(sys.argv) > 1 else STEPS[0]
    if start not in STEPS:
        sys.exit(f"Unknown step '{start}'. Choose from: {', '.join(STEPS)}")
    todo = STEPS[STEPS.index(start):]
    for i, step in enumerate(todo, 1):
        print(f"\n===== {i}/{len(todo)}  {step}.py =====", flush=True)
        began = time.time()
        code = subprocess.run([sys.executable, "-X", "utf8", ROOT / "src" / f"{step}.py"], cwd=ROOT).returncode
        if code:
            sys.exit(f"\n{step}.py failed. Fix the error above, then run:  run_all.py {step}")
        print(f"----- done in {time.time() - began:.0f} s", flush=True)
    print("\nAll done. Figures are in figures/. To open the app:  .venv/Scripts/python.exe -m streamlit run app/app.py")


if __name__ == "__main__":
    main()
