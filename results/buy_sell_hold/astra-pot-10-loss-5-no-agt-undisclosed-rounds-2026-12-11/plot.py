#!/usr/bin/env python3
"""Recreate the overview and Astra trajectories from this experiment's saved CSV."""
import importlib.util
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
IMPLEMENTATION = RESULTS.parent/'astra-pot-10-loss-2-no-agt-undisclosed-rounds-2026-12-11/plot.py'
spec = importlib.util.spec_from_file_location('paired_astra_undisclosed_plots', IMPLEMENTATION)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)

if __name__ == '__main__':
    plot.main(RESULTS)
