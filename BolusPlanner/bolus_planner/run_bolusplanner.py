"""Double-click / run this file to start BolusPlanner:  python run_bolusplanner.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bolusplanner.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
