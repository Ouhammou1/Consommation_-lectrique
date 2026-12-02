"""Complete pipeline: download -> preprocess -> analysis -> training -> evaluation.

Usage:
    python scripts/run_pipeline.py              # quick mode (development, ~3 min)
    python scripts/run_pipeline.py --mode full  # rigorous final evaluation (~25 min on a CPU)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def run(step: str, args: list[str]) -> None:
    print(f"\n=== {step} ===", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(SCRIPTS / args[0]), *args[1:]])
    if result.returncode != 0:
        print(f"Échec de l'étape « {step} » (code {result.returncode}). Pipeline interrompu.", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"--- {step} : {time.perf_counter() - t0:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args()
    run("Téléchargement du jeu de données", ["download_dataset.py"])
    run("Prétraitement", ["preprocess.py"])
    run("Analyse exploratoire", ["analyze.py"])
    run(f"Entraînement (mode {args.mode})", ["train_models.py", "--mode", args.mode])
    run("Évaluation", ["evaluate_models.py"])
    print("\nPipeline terminé. Lancez `make backend` puis `make frontend`.")


if __name__ == "__main__":
    main()
