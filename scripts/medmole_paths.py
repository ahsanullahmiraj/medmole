"""Where every file of the project lives, relative to the project folder."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def path(name):
    if name.startswith("09.2_"):
        folder = "checkpoints"
    elif name.startswith("09.1_"):
        folder = "results/logs"
    elif name.startswith("10."):
        folder = "results/router"
    elif name.endswith((".png", ".pdf")):
        folder = "results/figures"
    elif name.endswith((".graphml", ".gephi")):
        folder = "results/network"
    else:
        folder = "results/tables"
    os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    return os.path.join(ROOT, folder, name)
