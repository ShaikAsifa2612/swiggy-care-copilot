"""Run every step in order. Stops at the first failure."""
import subprocess
import sys

STEPS = [["src/generate_data.py"]] + [["-m", f"src.{name}"] for name in
         ["data", "features", "segments", "train", "predict", "text", "rag", "agent", "make_api_log", "make_readme"]]

for step in STEPS:
    print("\n>>> python", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], check=True)
print("\nAll steps finished.")
