"""Build a Kaggle submission for B-C1 or B-C2 with Chelsi's packager.

Run from the repository root AFTER training (train.py writes weights/B-C*.json):
    python3 -m team_b.src.models.chelsi.package --model linear     # B-C1
    python3 -m team_b.src.models.chelsi.package --model mlp        # B-C2

Output: team_b/outputs/B-C1.tar.gz or B-C2.tar.gz (git-ignored), smoke-tested
as a fresh process before it is written. Prints the archive SHA-256 to record
in team_b/submissions/register.csv.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from team_b.scripts import package_agent as pa

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["linear", "mlp"], required=True)
    ap.add_argument("--games", type=int, default=10, help="smoke-test games against random")
    args = ap.parse_args()

    model_id = "B-C1" if args.model == "linear" else "B-C2"
    weights = HERE / "weights" / f"{model_id}.json"
    if not weights.exists():
        raise SystemExit(f"{weights} not found: run train.py --model {args.model} first")

    # 1. Shared staging: deck.csv, cg/ engine, teamb/ (copy of team_b/src).
    pa.stage(pa.TEAM_B / "data" / "raw" / "deck_sample.csv")
    # 2. Swap in the B-C entry point and the weights (the packager skips *.json).
    shutil.copy2(HERE / "kaggle_main.py", pa.STAGING / "main.py")
    shutil.copy2(weights, pa.STAGING / "chelsi_model.json")
    # 3. Make sure the package really uses the model (not the baseline fallback).
    check = ("import os,sys; os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1]); ns={}; "
             "exec(open('main.py').read(), ns); "
             "from teamb.baseline import baseline_response; "
             "sys.exit('model NOT loaded: package would play the baseline' "
             "if ns['_inner'] is baseline_response else 0)")
    subprocess.run([sys.executable, "-I", "-c", check, str(pa.STAGING)], check=True)
    print(f"model check: {model_id} weights load inside the package")
    # 4. Smoke test the staged package, then build the archive.
    pa.smoke_test(args.games)
    pa.ARCHIVE = pa.OUT / f"{model_id}.tar.gz"
    pa.build_archive()


if __name__ == "__main__":
    main()
