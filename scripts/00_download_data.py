"""Step 00: Download the four MedMNIST+ datasets (224 px) from Zenodo with aria2."""

import subprocess
import sys

import medmole_paths as mp

DATA = mp.DATA
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist"]
SIZE = sys.argv[1] if len(sys.argv) > 1 else "224"

for f in TASKS:
    subprocess.run([
        "aria2c", "-x", "8", "-s", "8", "-c", "--file-allocation=none",
        "--max-tries=0", "--retry-wait=10",
        "-d", DATA, "-o", f"{f}_{SIZE}.npz",
        f"https://zenodo.org/records/10519652/files/{f}_{SIZE}.npz?download=1",
    ], check=True)
