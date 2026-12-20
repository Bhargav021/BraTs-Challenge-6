"""Training entry point (CLAUDE.md rule 3): `python -m src.train --config configs/<name>.yaml` runs codebase/Bratsv18.py main()."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "codebase"))
import Bratsv18

if __name__ == "__main__":
    Bratsv18.main()
