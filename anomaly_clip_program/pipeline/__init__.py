"""Modular AnomalyCLIP inference pipeline: load -> preprocess -> detect -> postprocess -> export."""
import sys
from pathlib import Path

# The vendored upstream packages (AnomalyCLIP_lib, prompt_ensemble) and `configuration`
# live one level up, in the program directory.
_PROGRAM_DIR = str(Path(__file__).resolve().parents[1])
if _PROGRAM_DIR not in sys.path:
    sys.path.insert(0, _PROGRAM_DIR)
