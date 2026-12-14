"""Start the demo page: python app.py (add --cpu to run without a GPU)."""

import os
import runpy
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
sys.path.insert(0, SCRIPTS)
runpy.run_path(os.path.join(SCRIPTS, "14_demo.py"), run_name="__main__")
