"""Command-line entry point for NeuroMPET."""

import sys
import os

# Allow project imports when this file is executed directly
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.pipeline import NeuroMPET

if __name__ == "__main__":
    plugin = NeuroMPET()
    plugin.run_pipeline()
