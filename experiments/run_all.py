"""Run every experiment in order, then rebuild results/RESULTS.md.

    python experiments/run_all.py            # all experiments (~6-8 min on 2 CPU cores)
    python experiments/run_all.py 3 5        # only experiments 3 and 5
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = sorted(HERE.glob("exp[0-9][0-9]_*.py"))
wanted = {int(a) for a in sys.argv[1:]}
for s in scripts:
    if wanted and int(s.name[3:5]) not in wanted:
        continue
    t = time.time()
    print(f"=== {s.name}", flush=True)
    subprocess.run([sys.executable, str(s)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    print(f"    done in {time.time() - t:.0f} s", flush=True)
subprocess.run([sys.executable, str(HERE / "make_report.py")], check=True)
