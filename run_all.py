"""Reproduce the R2 numerical study from its archived source records."""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
environment = os.environ.copy()
environment["OPENBLAS_NUM_THREADS"] = "2"
environment["OMP_NUM_THREADS"] = "2"
for name in ["prepare_data.py", "forecast.py", "dispatch.py", "report_metrics.py", "audit_outputs.py", "make_figures.py"]:
    print("Running", name, flush=True)
    subprocess.run([sys.executable, str(root / name)], cwd=root, env=environment, check=True)
